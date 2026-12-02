# -*- coding: utf-8 -*-
"""Métricas, escolha de limiar, calibração e intervalos por bootstrap."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, fbeta_score, log_loss, precision_score, recall_score, roc_auc_score)


def melhor_f2(y, p):
    """Limiar de maior F2 (recall pesa 4 vezes a precisão na média harmônica)."""
    limiares = np.unique(np.round(p, 3))
    f = [fbeta_score(y, p >= l, beta=2, zero_division=0) for l in limiares]
    return float(limiares[int(np.argmax(f))])


def medir(y, p, limiar):
    q = (p >= limiar).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, q).ravel())
    return dict(limiar=limiar, tn=tn, fp=fp, fn=fn, tp=tp, recall=recall_score(y, q),
                precisao=precision_score(y, q), f1=f1_score(y, q), f2=fbeta_score(y, q, beta=2),
                acuracia=accuracy_score(y, q), ap=average_precision_score(y, p), auc=roc_auc_score(y, p))


def ece(y, p, faixas=10):
    """Erro de calibração esperado em faixas de mesma largura."""
    q = np.clip((p * faixas).astype(int), 0, faixas - 1)
    return float(sum(abs(y[q == i].mean() - p[q == i].mean()) * (q == i).mean()
                     for i in range(faixas) if (q == i).any()))


def calibracao(y, p):
    return dict(brier=brier_score_loss(y, p), log_loss=log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), ece=ece(y, p))


def bootstrap_ap(y, p, n=2000, semente=42):
    """Intervalo de 95% da average precision, reamostrando clientes com reposição."""
    g = np.random.default_rng(semente)
    v = []
    for _ in range(n):
        i = g.integers(0, len(y), len(y))
        v.append(average_precision_score(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
