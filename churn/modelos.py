# -*- coding: utf-8 -*-
"""Modelos: redes em PyTorch (MLP e FT-Transformer), TabPFN e as referências clássicas.

As redes seguem a interface do scikit-learn (fit / predict_proba), para entrarem no mesmo
Pipeline e na mesma validação cruzada que as árvores.
"""
import math
import os

os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")   # aviso da biblioteca: > 1.000 linhas em CPU

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from xgboost import XGBClassifier

from .dados import CAT, SEMENTE, VARIAVEIS, preprocessador

S = SEMENTE
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


class _Rede(ClassifierMixin, BaseEstimator):
    """Laço de treino comum: AdamW, entropia cruzada binária e parada antecipada.

    15% do treino recebido vira validação interna. Com parada=True, o treino para após
    `paciencia` épocas sem melhora e volta aos melhores pesos.
    """
    _lote = 128

    def _construir(self, X):
        raise NotImplementedError

    def _saida(self, X):
        return self.net_(X)[:, 0]

    def fit(self, X, y):
        torch.manual_seed(self.semente)
        self.classes_ = np.array([0, 1])
        a, v, b, w = train_test_split(np.asarray(X, "float32"), np.asarray(y, "float32"),
                                      test_size=0.15, stratify=y, random_state=self.semente)
        a, v, b, w = map(torch.tensor, (a, v, b, w))
        self.net_ = self._construir(a)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        perda, melhor, espera, pesos = nn.BCEWithLogitsLoss(), 1e9, 0, None
        self.historico_ = []
        for ep in range(self.epocas):
            self.net_.train()
            for i in torch.randperm(len(a)).split(self._lote):
                if len(i) < 2:                                # BatchNorm precisa de 2 exemplos
                    continue
                opt.zero_grad()
                perda(self._saida(a[i]), b[i]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                l = perda(self._saida(v), w).item()
                if self.historico:
                    self.historico_.append((perda(self._saida(a), b).item(), l))
            if l < melhor - 1e-4:
                melhor, espera, self.melhor_epoca_ = l, 0, ep + 1
                pesos = {k: t.clone() for k, t in self.net_.state_dict().items()}
            else:
                espera += 1
                if self.parada and espera >= self.paciencia:
                    break
        self.epocas_ = ep + 1
        if self.parada:
            self.net_.load_state_dict(pesos)
        self.net_.eval()
        self.n_parametros_ = sum(p.numel() for p in self.net_.parameters())
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self._saida(torch.tensor(np.asarray(X, "float32")))).numpy()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class MLPTorch(_Rede):
    """MLP (Sessão 17) com BatchNorm, dropout, weight decay e parada antecipada (Sessão 18)."""

    def __init__(self, dropout=0.2, weight_decay=1e-4, lr=1e-3, epocas=200, paciencia=15, semente=S,
                 camadas=(64, 32, 16), bn=True, parada=True, historico=False):
        self.dropout, self.weight_decay, self.lr = dropout, weight_decay, lr
        self.epocas, self.paciencia, self.semente = epocas, paciencia, semente
        self.camadas, self.bn, self.parada, self.historico = camadas, bn, parada, historico

    def _construir(self, X):
        blocos, n = [], X.shape[1]
        for u in self.camadas:
            blocos.append(nn.Linear(n, u))
            if self.bn:
                blocos.append(nn.BatchNorm1d(u))
            blocos.append(nn.ReLU())
            if self.dropout:
                blocos.append(nn.Dropout(self.dropout))
            n = u
        return nn.Sequential(*blocos, nn.Linear(n, 1))


class _FT(nn.Module):
    """Cada variável vira um token; um token CLS reúne a informação por atenção."""

    def __init__(self, n_num, cardinalidades, d, camadas, cabecas, dropout):
        super().__init__()
        self.n_num = n_num
        self.w = nn.Parameter(torch.empty(n_num, d))
        self.b = nn.Parameter(torch.empty(n_num, d))
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        for p in (self.w, self.b, self.cls):
            nn.init.uniform_(p, -1 / math.sqrt(d), 1 / math.sqrt(d))
        self.emb = nn.ModuleList(nn.Embedding(c, d) for c in cardinalidades)
        bloco = nn.TransformerEncoderLayer(d, cabecas, 2 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(bloco, camadas, enable_nested_tensor=False)
        self.saida = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, X):
        num, cat = X[:, :self.n_num], X[:, self.n_num:].long()
        tokens = [self.cls.expand(len(X), -1, -1), num.unsqueeze(-1) * self.w + self.b]
        tokens += [e(cat[:, [j]].clamp(0, e.num_embeddings - 1)) for j, e in enumerate(self.emb)]
        return self.saida(self.enc(torch.cat(tokens, 1))[:, 0])


class FTTransformerTorch(_Rede):
    """Feature Tokenizer + Transformer (Gorishniy et al., 2021), treinado do zero nesta base.

    Espera as variáveis numéricas primeiro e as n_cat categóricas (inteiros) por último.
    """
    _lote = 256

    def __init__(self, d=32, camadas=2, cabecas=4, dropout=0.1, weight_decay=1e-4, lr=1e-3, epocas=120,
                 paciencia=12, semente=S, n_cat=len(CAT), parada=True, historico=False):
        self.d, self.camadas, self.cabecas, self.dropout = d, camadas, cabecas, dropout
        self.weight_decay, self.lr, self.epocas, self.paciencia = weight_decay, lr, epocas, paciencia
        self.semente, self.n_cat, self.parada, self.historico = semente, n_cat, parada, historico

    def fit(self, X, y):
        X = self._cat_positiva(X)
        self._card = [int(X[:, -self.n_cat + j].max()) + 1 for j in range(self.n_cat)]
        return super().fit(X, y)

    def _cat_positiva(self, X):
        X = np.array(X, "float32")
        X[:, -self.n_cat:] += 1                               # -1 (categoria desconhecida) vira 0
        return X

    def predict_proba(self, X):
        X = self._cat_positiva(X)
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(self._saida(q)) for q in torch.tensor(X).split(1024)]).numpy()
        return np.c_[1 - p, p]

    def _construir(self, X):
        return _FT(X.shape[1] - self.n_cat, self._card, self.d, self.camadas, self.cabecas, self.dropout)


class ConjuntoSementes(ClassifierMixin, BaseEstimator):
    """Média de redes que só diferem na semente (pesos iniciais, ordem dos lotes e validação interna)."""

    def __init__(self, base, sementes=(42, 43, 44, 45, 46)):
        self.base, self.sementes = base, sementes

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.redes_ = [clone(self.base).set_params(semente=s).fit(X, y) for s in self.sementes]
        return self

    def predict_proba(self, X):
        return np.mean([r.predict_proba(X) for r in self.redes_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def tabpfn():
    """TabPFN v2 (Hollmann et al., 2025): Transformer pré-treinado em tabelas sintéticas, sem ajuste de pesos."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=DISPOSITIVO, random_state=S)


_GRADE_MLP = {"m__dropout": [0.1, 0.3], "m__weight_decay": [1e-4, 1e-2]}

# nome: (construtor, grade de hiperparâmetros, tipo de pré-processamento)
MODELOS = {
    "base": (lambda: DummyClassifier(strategy="prior"), {}, "padrao"),
    "logistica": (lambda: LogisticRegression(max_iter=5000), {"m__C": [0.01, 0.1, 1, 10]}, "padrao"),
    "arvore": (lambda: DecisionTreeClassifier(random_state=S),
               {"m__max_depth": [4, 6, 8, 12], "m__min_samples_leaf": [1, 10, 30]}, "padrao"),
    "floresta": (lambda: RandomForestClassifier(300, random_state=S, n_jobs=-1),
                 {"m__max_features": ["sqrt", 0.5], "m__min_samples_leaf": [1, 5]}, "padrao"),
    "xgboost": (lambda: XGBClassifier(random_state=S, n_jobs=-1, eval_metric="logloss"),
                {"m__n_estimators": [300, 600], "m__learning_rate": [0.05, 0.1], "m__max_depth": [3, 5]}, "padrao"),
    "mlp": (lambda: MLPTorch(), _GRADE_MLP, "padrao"),
    "mlp_ple": (lambda: MLPTorch(), {**_GRADE_MLP, "prep__ple__n_faixas": [8, 24]}, "ple"),
    "ft": (lambda: FTTransformerTorch(), {"m__d": [32, 64], "m__dropout": [0.1, 0.2]}, "tokens"),
    "tabpfn": (tabpfn, {}, "padrao"),
}


def pipe(nome, variaveis=VARIAVEIS):
    construtor, _, tipo = MODELOS[nome]
    return Pipeline([("prep", preprocessador(variaveis, tipo)), ("m", construtor())])
