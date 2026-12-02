# -*- coding: utf-8 -*-
"""Figuras do relatório, geradas a partir de resultados/ (python -m churn figuras)."""
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dados import FIGURAS, dividir
from .protocolo import arquivo_variante, ler
from .resumo import REDES, ROTULOS, montar

VERMELHO, AZUL, AMBAR, VERDE, ROXO, CINZA = "#E50505", "#2A6FBB", "#B86E00", "#0E9460", "#9146B8", "#7A7A7A"
TINTA, MUDO, GRADE = "#212529", "#6B6B6B", "#E6E6E6"
COR = {"tabpfn": VERMELHO, "xgboost": AZUL, "mlp_ple": AMBAR, "mlp_ple5": AMBAR, "floresta": VERDE, "mlp": ROXO,
       "mlp5": ROXO, "ft": "#444444", "arvore": CINZA, "logistica": CINZA}
MARCA = {"tabpfn": "o", "xgboost": "s", "mlp_ple": "D", "floresta": "^", "mlp": "v", "logistica": "P", "arvore": "X"}

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#A6A6A6", "axes.labelcolor": TINTA, "text.color": TINTA,
                     "xtick.color": MUDO, "ytick.color": TINTA, "axes.grid": False, "figure.dpi": 100,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})


def br(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def _eixo_br(ax, qual="x", d=2):
    e = ax.xaxis if qual == "x" else ax.yaxis
    e.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: br(v, d)))


def _salvar(fig, nome):
    FIGURAS.mkdir(exist_ok=True)
    fig.savefig(FIGURAS / nome, facecolor="white")
    plt.close(fig)


def eda():
    X, y, _, _ = dividir()
    faixa = pd.cut(X["Total_Trans_Ct"], [0, 40, 50, 60, 70, 80, 200],
                   labels=["até 40", "41 a 50", "51 a 60", "61 a 70", "71 a 80", "81 ou mais"])
    t = pd.DataFrame({"f": faixa, "y": y}).groupby("f", observed=True)["y"].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.bar(t.index, t["mean"] * 100, width=0.55, color=[VERMELHO if i == 1 else "#B5B5B5" for i in range(len(t))])
    for i, (m, n) in enumerate(zip(t["mean"], t["count"])):
        ax.text(i, m * 100 + 1.2, f"{m * 100:.0f}%", ha="center", fontsize=10)
        ax.text(i, -11.5, f"n = {n:,}".replace(",", "."), ha="center", fontsize=8, color=MUDO)
    ax.set_ylim(0, 56)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Transações nos últimos 12 meses", labelpad=22)
    _salvar(fig, "01_eda_transacoes.png")


def treino():
    d = {v: ler(arquivo_variante("reg", v)) for v in ("sem regularização", "completo")}
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, v, tit in ((eixos[0], "sem regularização", "Sem regularização"), (eixos[1], "completo", "Com regularização")):
        h = np.array(next(q["historico"] for q in d[v] if q["historico"]))
        ep = np.arange(1, len(h) + 1)
        ax.plot(ep, h[:, 0], color=CINZA, lw=2)
        ax.plot(ep, h[:, 1], color=VERMELHO, lw=2)
        m = int(h[:, 1].argmin())
        ax.plot(ep[m], h[m, 1], "o", ms=7, color=VERMELHO, mec="white", mew=1.5)
        ax.annotate(f"menor perda: época {m + 1}", (ep[m], h[m, 1]), xytext=(len(h) * 0.04, 0.88),
                    textcoords="data", fontsize=8.5, color=TINTA,
                    arrowprops=dict(arrowstyle="-", color="#A6A6A6", lw=0.8))
        ax.text(ep[-1], h[-1, 0], " treino", va="center", fontsize=9, color=TINTA)
        ax.text(ep[-1], h[-1, 1], " validação", va="center", fontsize=9, color=TINTA)
        ax.set_title(tit)
        ax.set_xlabel("Época")
        ax.set_xlim(0, len(h) * 1.22)
        ax.yaxis.grid(True, color=GRADE, lw=0.8)
        ax.set_axisbelow(True)
        _eixo_br(ax, "y", 2)
    eixos[0].set_ylabel("Perda (entropia cruzada)")
    eixos[0].set_ylim(0, 1.05)
    fig.tight_layout(w_pad=2)
    _salvar(fig, "02_curvas_treino.png")


def _halteres(ax, rotulos, a, b, nome_a, nome_b, cor_a="#A6A6A6", cor_b=VERMELHO, d=3):
    pos = np.arange(len(rotulos))[::-1]
    for i, u, v in zip(pos, a, b):
        ax.plot([u, v], [i, i], color="#D0D0D0", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(a, pos, s=62, color=cor_a, zorder=2, edgecolor="white", linewidth=1.5, label=nome_a)
    ax.scatter(b, pos, s=62, color=cor_b, zorder=3, edgecolor="white", linewidth=1.5, label=nome_b)
    for i, v in zip(pos, b):
        ax.annotate(br(v, d), (v, i), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_yticks(pos, rotulos)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.7, len(rotulos) - 0.4)


def regularizacao(R):
    r = R["regularizacao"]
    nomes = list(r)
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    _halteres(ax, [n[0].upper() + n[1:] for n in nomes], [r[n]["ap_treino"] for n in nomes], [r[n]["ap"] for n in nomes],
              "Treino", "Validação")
    _eixo_br(ax)
    ax.set_xlabel("Average precision média (5 partições × 3 sementes)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=9)
    _salvar(fig, "03_regularizacao.png")


def placar(R):
    nomes = [n for n in R["cv"] if n not in ("base", "logistica", "arvore")]
    nomes = sorted(nomes, key=lambda n: -R["cv"][n]["ap"]) + ["arvore", "logistica"]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    pos = np.arange(len(nomes))[::-1]
    for i, n in zip(pos, nomes):
        rede = n in REDES
        c = VERMELHO if rede else "#555555"
        ax.scatter(R["cv"][n]["por_particao"], [i] * 5, s=26, color=c, alpha=0.35, linewidth=0, zorder=2)
        ax.scatter([R["cv"][n]["ap"]], [i], s=95, color=c, marker="D" if rede else "s", edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(1.006, i, br(R["cv"][n]["ap"]), va="center", fontsize=9.5)
    ax.set_yticks(pos, [ROTULOS[n] for n in nomes])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(nomes) - 0.2)
    ax.set_xlim(0.76, 1.0)
    _eixo_br(ax)
    ax.set_xlabel("Average precision (marca grande = média; pontos = as 5 partições)")
    h = [plt.Line2D([], [], marker="D", ls="", color=VERMELHO, ms=8, label="Deep learning"),
         plt.Line2D([], [], marker="s", ls="", color="#555555", ms=8, label="Modelos clássicos")]
    ax.legend(handles=h, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=9)
    _salvar(fig, "04_placar.png")


def curva(R):
    ns = sorted(R["curva"])
    tam = ns + [6886]
    ordem = ["tabpfn", "xgboost", "floresta", "mlp_ple", "mlp", "logistica"]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    fim = {}
    for n in ordem:
        if not all(n in R["curva"][t] for t in ns):
            continue
        v = [R["curva"][t][n]["ap"] for t in ns] + [R["cv"][n]["ap"]]
        ax.plot(range(len(tam)), v, color=COR[n], lw=2, marker=MARCA[n], ms=7, mec="white", mew=1.2, label=ROTULOS[n],
                zorder=4 if n == "tabpfn" else 3)
        fim[n] = v
    ax.set_xticks(range(len(tam)), [f"{t:,}".replace(",", ".") for t in tam])
    ax.set_xlabel("Clientes no treino (escala não linear)")
    ax.set_ylabel("Average precision média")
    ax.yaxis.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    _eixo_br(ax, "y", 1)
    ax.set_ylim(0.48, 1.0)
    for n, dy in (("tabpfn", 8), ("xgboost", -15)):
        ax.annotate(br(fim[n][1]), (1, fim[n][1]), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.5)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=2)
    _salvar(fig, "05_curva_aprendizado.png")


def limiar(R):
    t = R["limiar_tabpfn_curva"]
    x = [q["limiar"] for q in t]
    l = R["limiares"]["tabpfn"]["f2"]["limiar"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.plot(x, [q["recall"] for q in t], color=VERMELHO, lw=2)
    ax.plot(x, [q["precisao"] for q in t], color=AZUL, lw=2)
    ax.text(0.96, t[-1]["recall"], " Recall", va="center", fontsize=9)
    ax.text(0.96, t[-1]["precisao"], " Precisão", va="center", fontsize=9)
    ax.axvline(l, color="#555555", lw=1)
    ax.axvline(0.5, color="#BBBBBB", lw=1)
    ax.text(l + 0.01, 0.685, f"maior F2: {br(l)}", fontsize=8.5)
    ax.text(0.51, 0.685, "padrão: 0,5", fontsize=8.5, color=MUDO)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0.67, 1.0)
    ax.yaxis.grid(True, color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    _eixo_br(ax, "x", 1)
    _eixo_br(ax, "y", 1)
    ax.set_xlabel("Limiar de decisão")
    _salvar(fig, "06_limiar.png")


def ablacao(R):
    nomes = sorted(R["ablacao"], key=lambda n: -R["ablacao"][n]["ap"])
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    _halteres(ax, [ROTULOS[n] for n in nomes], [R["cv"][n]["ap"] for n in nomes], [R["ablacao"][n]["ap"] for n in nomes],
              "Com as 18 variáveis", "Sem as 4 de transação")
    _eixo_br(ax, "x", 1)
    ax.set_xlim(0.45, 1.02)
    ax.set_xlabel("Average precision média (5 partições)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=9)
    _salvar(fig, "07_ablacao.png")


def gerar():
    R = montar()
    eda()
    treino()
    regularizacao(R)
    placar(R)
    curva(R)
    limiar(R)
    ablacao(R)
    print("Figuras em", FIGURAS)
    return R
