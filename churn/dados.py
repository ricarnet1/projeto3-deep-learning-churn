# -*- coding: utf-8 -*-
"""Dados: carga conferida por SHA-256, limpeza, divisão estratificada e pré-processamento.

Todo pré-processador daqui é um transformador do scikit-learn. Ele entra no Pipeline
do modelo e é reajustado só com a parte de treino de cada partição.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

SEMENTE = 42
RAIZ = Path(__file__).resolve().parents[1]
ARQUIVO = RAIZ / "dados" / "BankChurners.csv"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"
SHA256 = "c91b525a2a6755a1b0b80dad1d0d008ca97ec4df34552c8f47ffa12b6184b779"

ALVO, POSITIVO = "Attrition_Flag", "Attrited Customer"
NUM_LOG = ["Credit_Limit", "Total_Trans_Amt"]                      # assimétricas: log1p
NUM = ["Customer_Age", "Dependent_count", "Months_on_book", "Total_Relationship_Count",
       "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Total_Revolving_Bal",
       "Total_Amt_Chng_Q4_Q1", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio"]
CAT = ["Gender", "Education_Level", "Marital_Status", "Income_Category", "Card_Category"]
VARIAVEIS = NUM_LOG + NUM + CAT                                    # 18 variáveis
TRANSACOES = ["Total_Trans_Ct", "Total_Trans_Amt", "Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"]


def carregar():
    """Lê o CSV e recusa qualquer arquivo diferente do usado no trabalho."""
    digest = hashlib.sha256(ARQUIVO.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 inesperado em {ARQUIVO}: {digest}")
    return pd.read_csv(ARQUIVO)


def preparar(df):
    """Separa as 18 variáveis e o alvo (1 = cliente que saiu).

    Ficam de fora: o identificador, Avg_Open_To_Buy (= limite - saldo rotativo) e as duas
    colunas Naive_Bayes_Classifier_*, que são saídas de um modelo treinado com o alvo.
    """
    assert df["CLIENTNUM"].is_unique and not df.isna().any().any()
    redundante = df["Credit_Limit"] - df["Total_Revolving_Bal"] - df["Avg_Open_To_Buy"]
    assert redundante.abs().max() < 1e-6
    return df[VARIAVEIS].copy(), (df[ALVO] == POSITIVO).astype(int).to_numpy()


def dividir():
    """Devolve X, y de desenvolvimento (8.607 clientes) e X, y de teste (1.520).

    A divisão original era 70/15/15; treino e validação são reunidos, porque aqui a
    validação é cruzada. O teste só é lido pela etapa "final".
    """
    X, y = preparar(carregar())
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEMENTE)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=1520, stratify=y_tmp, random_state=SEMENTE)
    return pd.concat([X_tr, X_va]).reset_index(drop=True), np.r_[y_tr, y_va], X_te, y_te


class CodificacaoPLE(TransformerMixin, BaseEstimator):
    """Codificação linear por partes (piecewise linear encoding, Gorishniy et al., 2022).

    Cada variável numérica vira um vetor: uma componente por faixa entre quantis do treino,
    que vale 0 antes da faixa, 1 depois dela e sobe em linha reta dentro dela. A rede passa a
    receber "cortes" prontos, parecidos com os de uma árvore.
    """

    def __init__(self, n_faixas=16):
        self.n_faixas = n_faixas

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q = np.linspace(0, 1, self.n_faixas + 1)
        self.cortes_ = [np.unique(np.quantile(X[:, j], q)) for j in range(X.shape[1])]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        partes = []
        for j, c in enumerate(self.cortes_):
            if len(c) < 2:                                   # variável constante no treino
                partes.append(np.zeros((len(X), 1)))
                continue
            minimo, maximo = np.zeros(len(c) - 1), np.ones(len(c) - 1)
            minimo[0], maximo[-1] = -2.0, 3.0                # extrapolação limitada fora do treino
            partes.append(np.clip((X[:, [j]] - c[:-1]) / np.diff(c), minimo, maximo))
        return np.hstack(partes)


def preprocessador(variaveis=VARIAVEIS, tipo="padrao", n_faixas=16):
    """tipo = "padrao" (padronização + one-hot), "ple" (PLE + one-hot) ou
    "tokens" (padronização + categorias em inteiros, para o FT-Transformer)."""
    nl = [c for c in NUM_LOG if c in variaveis]
    nn = [c for c in NUM if c in variaveis]
    cat = [c for c in CAT if c in variaveis]
    onehot = ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)
    if tipo == "ple":
        return ColumnTransformer([("ple", CodificacaoPLE(n_faixas), nl + nn), onehot])
    blocos = []
    if nl:
        blocos.append(("log", Pipeline([("log1p", FunctionTransformer(np.log1p)), ("pad", StandardScaler())]), nl))
    if nn:
        blocos.append(("num", StandardScaler(), nn))
    if tipo == "tokens":
        blocos.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat))
    else:
        blocos.append(onehot)
    return ColumnTransformer(blocos)
