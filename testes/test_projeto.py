# -*- coding: utf-8 -*-
"""Verificações do protocolo (python -m unittest discover -s testes -v). Levam menos de 1 minuto."""
import json
import sys
import unittest
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import average_precision_score

from churn.dados import CAT, RESULTADOS, VARIAVEIS, CodificacaoPLE, carregar, dividir, preparar, preprocessador
from churn.modelos import FTTransformerTorch, MLPTorch, pipe
from churn.protocolo import externas, fora_da_particao


class Dados(unittest.TestCase):
    def test_tamanhos_da_divisao(self):
        X, y, X_te, y_te = dividir()
        self.assertEqual((len(X), int(y.sum()), len(X_te), int(y_te.sum())), (8607, 1383, 1520, 244))

    def test_teste_e_desenvolvimento_nao_se_misturam(self):
        X0, _ = preparar(carregar())
        _, _, X_te, _ = dividir()
        resto = X0.drop(index=X_te.index)
        X, _, _, _ = dividir()
        self.assertEqual(len(resto) + len(X_te), len(X0))
        self.assertEqual(sorted(map(tuple, resto.astype(str).to_numpy())), sorted(map(tuple, X.astype(str).to_numpy())))

    def test_colunas_que_vazam_ficam_de_fora(self):
        for c in ("CLIENTNUM", "Avg_Open_To_Buy"):
            self.assertNotIn(c, VARIAVEIS)
        self.assertFalse([c for c in VARIAVEIS if c.startswith("Naive_Bayes")])

    def test_particoes_cobrem_cada_cliente_uma_vez_e_sao_estratificadas(self):
        X, y, _, _ = dividir()
        vistos = np.concatenate([va for _, va in externas(X, y)])
        self.assertEqual(sorted(vistos), list(range(len(y))))
        for tr, va in externas(X, y):
            self.assertFalse(set(tr) & set(va))
            self.assertAlmostEqual(y[va].mean(), y.mean(), places=2)


class Preprocessamento(unittest.TestCase):
    def test_ple_so_usa_o_treino_e_e_monotona(self):
        g = np.random.default_rng(0)
        treino = g.normal(size=(500, 2))
        ple = CodificacaoPLE(8).fit(treino)
        antes = [c.copy() for c in ple.cortes_]
        saida = ple.transform(np.vstack([treino * 100, treino]))
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(antes, ple.cortes_)))
        self.assertTrue(saida.min() >= -2 and saida.max() <= 3)
        x = np.sort(treino[:, 0])
        soma = ple.transform(np.c_[x, x])[:, :len(ple.cortes_[0]) - 1].sum(1)
        self.assertTrue((np.diff(soma) >= -1e-12).all())

    def test_categoria_nova_nao_quebra(self):
        X, y, _, _ = dividir()
        novo = X.iloc[:5].copy()
        novo[CAT[1]] = "Categoria inexistente"
        for tipo in ("padrao", "ple", "tokens"):
            p = preprocessador(tipo=tipo).fit(X.iloc[:300])
            self.assertFalse(np.isnan(np.asarray(p.transform(novo), float)).any())


class Redes(unittest.TestCase):
    def test_mesma_semente_mesma_previsao(self):
        X, y, _, _ = dividir()
        a, b = (pipe("mlp").set_params(m__epocas=3).fit(X.iloc[:600], y[:600]).predict_proba(X.iloc[600:700])[:, 1]
                for _ in range(2))
        np.testing.assert_array_equal(a, b)

    def test_parametros_da_mlp(self):
        X, y, _, _ = dividir()
        m = pipe("mlp").set_params(m__epocas=1).fit(X.iloc[:600], y[:600]).named_steps["m"]
        n = m.net_[0].in_features
        esperado = (n * 64 + 64) + 128 + (64 * 32 + 32) + 64 + (32 * 16 + 16) + 32 + 17
        self.assertEqual(m.n_parametros_, esperado)

    def test_ft_transformer_aceita_categoria_desconhecida(self):
        X, y, _, _ = dividir()
        novo = X.iloc[600:610].copy()
        novo[CAT[2]] = "???"
        m = pipe("ft").set_params(m=FTTransformerTorch(d=16, camadas=1, epocas=1)).fit(X.iloc[:600], y[:600])
        p = m.predict_proba(novo)[:, 1]
        self.assertTrue(((p > 0) & (p < 1)).all())


class Resultados(unittest.TestCase):
    def test_ap_gravada_confere_com_as_previsoes_gravadas(self):
        _, y, _, _ = dividir()
        arquivos = list(RESULTADOS.glob("cv_*_*.json")) + list(RESULTADOS.glob("abl_*_*.json"))
        self.assertTrue(arquivos)
        for a in arquivos:
            r = json.loads(a.read_text(encoding="utf-8"))
            self.assertAlmostEqual(r["ap"], average_precision_score(y[r["idx"]], r["p"]), places=9, msg=a.name)

    def test_previsoes_fora_da_particao_completas(self):
        for nome in ("xgboost", "tabpfn", "mlp"):
            _, p = fora_da_particao(nome)
            self.assertTrue(((p >= 0) & (p <= 1)).all() and (p > 0).mean() > 0.99)


if __name__ == "__main__":
    unittest.main()
