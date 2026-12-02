# -*- coding: utf-8 -*-
"""Protocolo de avaliação.

  * Métrica definida antes do treino: average precision (AP), porque só 16% dos clientes saem.
  * Validação cruzada ANINHADA nos 8.607 clientes de desenvolvimento: 5 partições externas
    medem o desempenho e 3 internas escolhem hiperparâmetros (GridSearchCV).
  * O TabPFN não tem ajuste: roda com a configuração padrão nas mesmas 5 partições.
  * Limiar de decisão: o de maior F2 nas previsões fora da partição.
  * O conjunto de teste (1.520) só é lido pela etapa "final", com o modelo escolhido.

Cada etapa grava um JSON por modelo e partição em resultados/ e pode ser retomada.
"""
import json
import os
import time
import unicodedata

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .dados import RESULTADOS, SEMENTE, TRANSACOES, VARIAVEIS, dividir
from .metricas import melhor_f2, medir
from .modelos import MODELOS, ConjuntoSementes, MLPTorch, pipe

S = SEMENTE
RESULTADOS.mkdir(exist_ok=True)


def ler(nome):
    return json.loads((RESULTADOS / nome).read_text(encoding="utf-8"))


def gravar(nome, obj):
    (RESULTADOS / nome).write_text(json.dumps(obj), encoding="utf-8", newline="\n")


def externas(X, y):
    return list(StratifiedKFold(5, shuffle=True, random_state=S).split(X, y))


def particoes(X, y):
    """As 5 partições externas, ou só as da variável de ambiente PARTICOES (ex.: "1,3"), para rodar em paralelo."""
    so = os.environ.get("PARTICOES")
    return [(k, tr, va) for k, (tr, va) in enumerate(externas(X, y), 1) if not so or str(k) in so.split(",")]


def ajustar(nome, X, y, variaveis=VARIAVEIS):
    """Busca em grade com 3 partições internas; devolve o pipeline reajustado e os parâmetros."""
    grade = MODELOS[nome][1]
    p = pipe(nome, variaveis)
    if not grade:
        return p.fit(X[variaveis], y), {}
    g = GridSearchCV(p, grade, scoring="average_precision",
                     cv=StratifiedKFold(3, shuffle=True, random_state=S)).fit(X[variaveis], y)
    return g.best_estimator_, g.best_params_


def _registro(m, X, y, tr, va, variaveis, par, t_ajuste, ap_treino=True):
    t = time.perf_counter()
    p = m.predict_proba(X.iloc[va][variaveis])[:, 1]
    t_prev = time.perf_counter() - t
    a = None
    if ap_treino:
        a = float(average_precision_score(y[tr], m.predict_proba(X.iloc[tr][variaveis])[:, 1]))
    return dict(ap=float(average_precision_score(y[va], p)), auc=float(roc_auc_score(y[va], p)),
                ap_treino=a, params=dict(par), seg_ajuste=t_ajuste, seg_prev=t_prev,
                idx=va.tolist(), p=p.tolist())


def etapa_cv(sufixo="cv", variaveis=VARIAVEIS, nomes=None):
    X, y, _, _ = dividir()
    for nome in nomes or MODELOS:
        for k, tr, va in particoes(X, y):
            arq = f"{sufixo}_{nome}_{k}.json"
            if (RESULTADOS / arq).exists():
                continue
            t = time.perf_counter()
            m, par = ajustar(nome, X.iloc[tr], y[tr], variaveis)
            r = _registro(m, X, y, tr, va, variaveis, par, time.perf_counter() - t,
                          ap_treino=nome not in ("tabpfn", "base"))     # caro demais no TabPFN
            gravar(arq, r)
            print(f"{sufixo} {nome:9s} {k} AP {r['ap']:.4f} AUC {r['auc']:.4f} "
                  f"{r['seg_ajuste']:.0f}s+{r['seg_prev']:.0f}s {par}", flush=True)


def etapa_conjunto(nomes=("mlp", "mlp_ple")):
    """Média de 5 redes com os hiperparâmetros já escolhidos em cada partição externa."""
    X, y, _, _ = dividir()
    for nome in nomes:
        for k, (tr, va) in enumerate(externas(X, y), 1):
            arq = f"cv_{nome}5_{k}.json"
            if (RESULTADOS / arq).exists():
                continue
            par = ler(f"cv_{nome}_{k}.json")["params"]
            m = pipe(nome).set_params(**par)
            m.set_params(m=ConjuntoSementes(m.named_steps["m"]))
            t = time.perf_counter()
            m.fit(X.iloc[tr], y[tr])
            r = _registro(m, X, y, tr, va, VARIAVEIS, par, time.perf_counter() - t)
            pe = m.named_steps["m"].redes_
            Z = m.named_steps["prep"].transform(X.iloc[va])
            r["ap_por_semente"] = [float(average_precision_score(y[va], q.predict_proba(Z)[:, 1])) for q in pe]
            gravar(arq, r)
            print(f"conjunto {nome} {k} AP {r['ap']:.4f} por semente {np.round(r['ap_por_semente'], 4)}", flush=True)


# Retirada de um componente por vez (dropout 0,1 e weight decay 0,01: os mais escolhidos na busca).
VARIANTES = {
    "completo": {},
    "sem BatchNorm": dict(bn=False),
    "sem dropout": dict(dropout=0.0),
    "sem weight decay": dict(weight_decay=0.0),
    "sem parada antecipada": dict(parada=False),
    "sem regularização": dict(bn=False, dropout=0.0, weight_decay=0.0, parada=False),
}
CAPACIDADE = {"sem camada oculta": (), "16": (16,), "64-32-16": (64, 32, 16),
              "256-128-64": (256, 128, 64), "512-256-128": (512, 256, 128)}


def arquivo_variante(grupo, chave):
    sem_acento = unicodedata.normalize("NFKD", chave).encode("ascii", "ignore").decode().replace(" ", "-")
    return f"dl_{grupo}_{sem_acento}.json"


def _rodar_variante(chave, grupo, kw, sementes, com_historico=False):
    arq = arquivo_variante(grupo, chave)
    if (RESULTADOS / arq).exists():
        return
    X, y, _, _ = dividir()
    linhas = []
    for k, (tr, va) in enumerate(externas(X, y), 1):
        for s in sementes:
            m = pipe("mlp")
            m.set_params(m=MLPTorch(**{**dict(dropout=0.1, weight_decay=0.01), **kw}, semente=s,
                                    historico=com_historico and k == 1 and s == sementes[0]))
            t = time.perf_counter()
            m.fit(X.iloc[tr], y[tr])
            seg = time.perf_counter() - t
            r = m.named_steps["m"]
            linhas.append(dict(
                particao=k, semente=s, seg=seg, epocas=r.epocas_, melhor_epoca=r.melhor_epoca_,
                parametros=r.n_parametros_,
                ap=float(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1])),
                ap_treino=float(average_precision_score(y[tr], m.predict_proba(X.iloc[tr])[:, 1])),
                historico=r.historico_))
    gravar(arq, linhas)
    print(f"{grupo} {chave:22s} AP treino {np.mean([q['ap_treino'] for q in linhas]):.4f} "
          f"val {np.mean([q['ap'] for q in linhas]):.4f}  {np.mean([q['seg'] for q in linhas]):.1f}s", flush=True)


def etapa_regularizacao(so=None):
    for nome, kw in VARIANTES.items():
        if not so or nome in so:
            _rodar_variante(nome, "reg", kw, (42, 43, 44), com_historico=True)
    for nome, c in CAPACIDADE.items():
        if not so or nome in so:
            _rodar_variante(nome, "cap", dict(camadas=c), (42, 43, 44))


def etapa_curva(nomes=None, tamanhos=(100, 250, 500, 1000, 2500)):
    """Curva de aprendizado: cada modelo é reajustado (com nova busca) só com n clientes."""
    X, y, _, _ = dividir()
    nomes = nomes or [m for m in MODELOS if m not in ("base", "ft")]
    for n in tamanhos:
        for k, (tr, va) in enumerate(externas(X, y), 1):
            arq = f"curva_{n}_{k}.json"
            r = ler(arq) if (RESULTADOS / arq).exists() else {}
            falta = [m for m in nomes if m not in r]
            if not falta:
                continue
            sub, _ = train_test_split(tr, train_size=n, stratify=y[tr], random_state=S + k)
            for nome in falta:
                m, _ = ajustar(nome, X.iloc[sub], y[sub])
                r[nome] = float(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            gravar(arq, r)
            print("curva", n, k, {a: round(r[a], 3) for a in falta}, flush=True)


def etapa_ablacao(nomes=None):
    """Repete a validação cruzada sem as 4 variáveis de transação."""
    etapa_cv("abl", [v for v in VARIAVEIS if v not in TRANSACOES],
             nomes or [m for m in MODELOS if m not in ("base", "ft")])


def fora_da_particao(nome, sufixo="cv"):
    """Previsões de cada cliente feitas pelo modelo que não o viu no treino."""
    _, y, _, _ = dividir()
    p = np.zeros(len(y))
    for k in range(1, 6):
        r = ler(f"{sufixo}_{nome}_{k}.json")
        p[r["idx"]] = r["p"]
    return y, p


def etapa_tempos():
    """Tempo de UM treino e da previsão de uma partição (1.722 clientes), com os parâmetros já escolhidos.

    Rodar sozinho, sem outro processo. O TabPFN usa os tempos medidos na própria validação cruzada.
    """
    X, y, _, _ = dividir()
    tr, va = externas(X, y)[0]
    t = {}
    for nome in ("logistica", "arvore", "floresta", "xgboost", "mlp", "mlp_ple", "mlp_ple5", "ft"):
        base = nome.removesuffix("5")
        m = pipe(base).set_params(**ler(f"cv_{base}_1.json")["params"])
        if nome.endswith("5"):
            m.set_params(m=ConjuntoSementes(m.named_steps["m"]))
        a = time.perf_counter()
        m.fit(X.iloc[tr], y[tr])
        b = time.perf_counter()
        m.predict_proba(X.iloc[va])
        rede = m.named_steps["m"]
        rede = rede.redes_[0] if hasattr(rede, "redes_") else rede
        t[nome] = dict(treino=b - a, previsao=time.perf_counter() - b, parametros=getattr(rede, "n_parametros_", None),
                       epocas=getattr(rede, "epocas_", None))
        print(nome, t[nome], flush=True)
    r = [ler(f"cv_tabpfn_{k}.json") for k in range(1, 6)]
    t["tabpfn"] = dict(treino=float(np.median([q["seg_ajuste"] for q in r])),
                       previsao=float(np.median([q["seg_prev"] for q in r])), parametros=None, epocas=None)
    gravar("tempos.json", t)


def etapa_final(nome):
    """Usa o teste: só deve rodar com o modelo escolhido na validação cruzada."""
    X, y, X_te, y_te = dividir()
    limiar = melhor_f2(*fora_da_particao(nome))
    m, par = ajustar(nome, X, y)
    p = m.predict_proba(X_te)[:, 1]
    np.save(RESULTADOS / "final_p.npy", p)
    gravar("final.json", dict(modelo=nome, params=par, limiar_f2=medir(y_te, p, limiar),
                              limiar_05=medir(y_te, p, 0.5)))
