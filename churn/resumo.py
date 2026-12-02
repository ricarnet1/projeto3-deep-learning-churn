# -*- coding: utf-8 -*-
"""Reúne os JSON de resultados/ nos números que aparecem no relatório (resultados/resumo.json)."""
import json

import numpy as np

from .dados import CAT, RESULTADOS, VARIAVEIS, carregar, dividir
from .metricas import bootstrap_ap, calibracao, medir, melhor_f2
from .protocolo import CAPACIDADE, VARIANTES, arquivo_variante, fora_da_particao, ler

ROTULOS = {"tabpfn": "TabPFN v2 (pré-treinado)", "xgboost": "XGBoost", "floresta": "Random forest",
           "mlp_ple5": "MLP + PLE, 5 sementes", "mlp_ple": "MLP + PLE", "ft": "FT-Transformer",
           "mlp5": "MLP, 5 sementes", "mlp": "MLP", "arvore": "Árvore de decisão",
           "logistica": "Regressão logística", "base": "Chute (prevalência)"}
REDES = ("tabpfn", "mlp_ple5", "mlp_ple", "ft", "mlp5", "mlp")


def _cv(nome, sufixo="cv"):
    r = [ler(f"{sufixo}_{nome}_{k}.json") for k in range(1, 6)]
    ap = np.array([q["ap"] for q in r])
    treino = [q["ap_treino"] for q in r]
    return dict(ap=float(ap.mean()), dp=float(ap.std(ddof=1)), por_particao=ap.tolist(),
                auc=float(np.mean([q["auc"] for q in r])),
                ap_treino=None if None in treino else float(np.mean(treino)),
                seg_ajuste=float(np.median([q["seg_ajuste"] for q in r])),
                seg_prev=float(np.median([q["seg_prev"] for q in r])),
                params=[q["params"] for q in r], por_semente=[q.get("ap_por_semente") for q in r])


def _pareada(a, b):
    d = np.array(a["por_particao"]) - np.array(b["por_particao"])
    return dict(media=float(d.mean()), minimo=float(d.min()), maximo=float(d.max()), vitorias=int((d > 0).sum()),
                por_particao=d.tolist())


def _erros(nome="tabpfn"):
    """Quem o modelo final perde: perfil e recall por grupo, nas previsões fora da partição."""
    from scipy.stats import fisher_exact
    X, y, _, _ = dividir()
    perdidos = {}
    for m in ("tabpfn", "xgboost", "mlp", "floresta"):
        _, p = fora_da_particao(m)
        perdidos[m] = set(np.where((y == 1) & (p < melhor_f2(y, p)))[0].tolist())
    _, p = fora_da_particao(nome)
    q = p >= melhor_f2(y, p)
    tipo = np.where(y == 1, np.where(q, "encontrados", "perdidos"), np.where(q, "contatos à toa", "ficaram"))
    colunas = ["Total_Trans_Ct", "Total_Revolving_Bal", "Total_Relationship_Count", "Total_Ct_Chng_Q4_Q1"]
    perfil = {t: {c: float(X.loc[tipo == t, c].median()) for c in colunas} for t in np.unique(tipo)}
    grupos = {"sexo: homens": X["Gender"] == "M", "sexo: mulheres": X["Gender"] == "F",
              "saldo rotativo zero": X["Total_Revolving_Bal"] == 0, "saldo rotativo positivo": X["Total_Revolving_Bal"] > 0,
              "até 50 transações": X["Total_Trans_Ct"] <= 50,
              "51 a 60 transações": X["Total_Trans_Ct"].between(51, 60),
              "61 a 80 transações": X["Total_Trans_Ct"].between(61, 80),
              "81 ou mais transações": X["Total_Trans_Ct"] > 80}
    recall = {}
    for g, masc in grupos.items():
        masc = masc.to_numpy()
        s, a = int((masc & (y == 1)).sum()), int((masc & (y == 1) & q).sum())
        recall[g] = dict(saidas=s, perdidos=s - a, recall=a / s, contatos_a_toa=int((masc & (y == 0) & q).sum()))
    t = lambda a, b: float(fisher_exact([[recall[a]["perdidos"], recall[a]["saidas"] - recall[a]["perdidos"]],
                                         [recall[b]["perdidos"], recall[b]["saidas"] - recall[b]["perdidos"]]])[1])
    return dict(perfil=perfil, recall=recall, p_sexo=t("sexo: homens", "sexo: mulheres"),
                p_saldo=t("saldo rotativo positivo", "saldo rotativo zero"),
                perdidos={m: len(v) for m, v in perdidos.items()},
                perdidos_por_todos=len(set.intersection(*perdidos.values())),
                perdidos_tabpfn_e_outro=len(perdidos["tabpfn"] & set.union(*(v for m, v in perdidos.items() if m != "tabpfn"))))


def montar():
    existe = lambda n, s="cv": (RESULTADOS / f"{s}_{n}_5.json").exists()
    X, y, X_te, y_te = dividir()
    df = carregar()
    R = {"dados": dict(n=len(df), variaveis=len(VARIAVEIS), dev=len(y), dev_pos=int(y.sum()), teste=len(y_te),
                       teste_pos=int(y_te.sum()), prevalencia=float(np.r_[y, y_te].mean()),
                       desconhecido={c: int((df[c] == "Unknown").sum()) for c in CAT})}
    nomes = [n for n in ROTULOS if existe(n)]
    R["cv"] = {n: _cv(n) for n in nomes}
    R["ablacao"] = {n: _cv(n, "abl") for n in nomes if existe(n, "abl")}
    pares = [("tabpfn", "xgboost"), ("xgboost", "floresta"), ("mlp_ple", "mlp"), ("mlp5", "mlp"), ("mlp_ple5", "mlp_ple"),
             ("mlp_ple5", "floresta"), ("xgboost", "mlp_ple5"), ("tabpfn", "mlp_ple5"), ("ft", "mlp"), ("ft", "floresta"),
             ("mlp_ple5", "ft"), ("floresta", "mlp"), ("xgboost", "ft"), ("tabpfn", "ft"), ("mlp", "logistica")]
    R["pareadas"] = {f"{a}-{b}": _pareada(R["cv"][a], R["cv"][b]) for a, b in pares if a in R["cv"] and b in R["cv"]}
    if "tabpfn" in R["ablacao"]:
        R["pareadas_ablacao"] = {"tabpfn-xgboost": _pareada(R["ablacao"]["tabpfn"], R["ablacao"]["xgboost"])}
    R["limiares"], R["calibracao"] = {}, {}
    for n in nomes:
        if n == "base":
            continue
        yy, p = fora_da_particao(n)
        l = melhor_f2(yy, p)
        R["limiares"][n] = dict(f2=medir(yy, p, l), meio=medir(yy, p, 0.5))
        R["calibracao"][n] = calibracao(yy, p)
    yy, p = fora_da_particao("tabpfn")
    R["limiar_tabpfn_curva"] = [medir(yy, p, t) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    R["curva"] = {}
    for n in (100, 250, 500, 1000, 2500):
        r = [ler(f"curva_{n}_{k}.json") for k in range(1, 6)]
        R["curva"][n] = {m: dict(ap=float(np.mean([q[m] for q in r])), dp=float(np.std([q[m] for q in r], ddof=1)))
                         for m in r[0] if all(m in q for q in r)}
    for grupo, ordem, chave in (("reg", VARIANTES, "regularizacao"), ("cap", CAPACIDADE, "capacidade")):
        R[chave] = {}
        for v in ordem:
            arq = arquivo_variante(grupo, v)
            if not (RESULTADOS / arq).exists():
                continue
            d = ler(arq)
            R[chave][v] = dict(
                ap=float(np.mean([q["ap"] for q in d])),
                dp_sementes=float(np.mean([np.std([q["ap"] for q in d if q["particao"] == k], ddof=1) for k in range(1, 6)])),
                ap_treino=float(np.mean([q["ap_treino"] for q in d])), epocas=float(np.mean([q["epocas"] for q in d])),
                parametros=d[0]["parametros"],
                por_particao=[float(np.mean([q["ap"] for q in d if q["particao"] == k])) for k in range(1, 6)])
    if (RESULTADOS / "tempos.json").exists():
        R["tempos"] = ler("tempos.json")
    R["erros"] = _erros()
    f = ler("final.json")
    pf = np.load(RESULTADOS / "final_p.npy")
    R["final"] = f
    R["final"]["ic95_ap"] = bootstrap_ap(y_te, pf)
    (RESULTADOS / "resumo.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return R
