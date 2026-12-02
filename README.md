# Deep learning em dados tabulares: quando uma rede neural alcança as árvores?

Projeto 3 (deep learning) de *Introduction to Machine Learning*, Insper, Prof. Fábio José Ayres.
Autor: Ricardo Massafelli Battistuta. Tema discutido com o professor em aula.

Este repositório tem o código, a base e os resultados. O relatório e o vídeo são entregues à parte.

## A pergunta

Prever quais clientes de cartão de crédito vão sair do banco (churn) é uma tarefa em tabela, e em tabelas as
árvores costumam vencer as redes neurais. Este projeto mede a distância, testa por que ela existe e verifica se uma
rede pré-treinada (TabPFN v2) muda o resultado.

## A resposta

| Modelo | AP (média ± desvio) | AUC-ROC | Deep learning |
| --- | --- | --- | --- |
| **TabPFN v2** (pré-treinado, sem ajuste) | 0,981 ± 0,003 | 0,996 | sim |
| XGBoost | 0,976 ± 0,004 | 0,994 | não |
| MLP + PLE, média de 5 sementes | 0,973 ± 0,005 | 0,994 | sim |
| MLP + PLE | 0,966 ± 0,005 | 0,991 | sim |
| FT-Transformer (do zero) | 0,958 ± 0,003 | 0,991 | sim |
| Random forest | 0,953 ± 0,006 | 0,988 | não |
| MLP, média de 5 sementes | 0,943 ± 0,014 | 0,986 | sim |
| MLP 64-32-16 | 0,932 ± 0,018 | 0,982 | sim |
| Árvore de decisão | 0,854 ± 0,011 | 0,957 | não |
| Regressão logística | 0,794 ± 0,016 | 0,937 | não |

Médias das 5 partições externas da validação cruzada aninhada (8.607 clientes).

- **A MLP comum perde do random forest e do XGBoost.** Representação pesa mais que arquitetura e que variância: codificação linear por partes
  (PLE) +0,034, Transformer do zero +0,026, média de 5 sementes +0,011 de AP. Redes maiores pioraram.
- **Com PLE e média de 5 redes, a rede do zero chega a 0,973**, a 0,003 do XGBoost.
- **O TabPFN vence o XGBoost nas 5 partições**, por 0,006 em média. Com 250 clientes, 0,914 contra 0,799.
  O preço é a previsão: cerca de 12 minutos para 1.722 clientes em CPU.
- **Teste (só o TabPFN):** 228 das 244 saídas encontradas, 35 contatos à toa, AP 0,971 (IC 95% 0,956 a 0,984).
- **Limite principal:** sem as 4 variáveis de transação a AP cai para 0,653. A base não tem datas, então pode haver
  vazamento temporal.

![Placar](figuras/04_placar.png)

## Protocolo

1. 10.127 clientes, 16,1% saíram. Divisão estratificada: 8.607 para desenvolvimento e 1.520 para teste.
2. Métrica definida antes do treino: average precision (AP). Um chute vale 0,161.
3. Validação cruzada aninhada no desenvolvimento: 5 partições externas medem, 3 internas ajustam.
4. Todo pré-processamento fica dentro do `Pipeline`.
5. O limiar (maior F2) sai das previsões fora da partição. O teste é lido uma vez, com modelo e limiar já escolhidos.

Ressalva: em versões anteriores do trabalho, modelos sem ajuste já tinham sido medidos neste teste. A escolha
desta rodada usou só a validação cruzada, que é o resultado que defendo; o teste serve de conferência.

## Como rodar

```bash
pip install -r requirements.txt
python -m churn figuras            # refaz tabelas e figuras a partir de resultados/ (1 min)
python -m unittest discover -s testes -v

python -m churn cv                 # validação cruzada aninhada (pula o que já está em resultados/)
python -m churn conjunto           # média de 5 sementes
python -m churn regularizacao      # retirada de componentes e capacidade da MLP
python -m churn curva              # curva de aprendizado
python -m churn ablacao            # sem as 4 variáveis de transação
python -m churn tempos             # tempo de um treino e de uma previsão de cada modelo
python -m churn final tabpfn       # modelo escolhido, conjunto de teste
```

Para recalcular uma etapa, apague os arquivos dela em `resultados/`. Para rodar partições em paralelo, use a variável de
ambiente `PARTICOES` (por exemplo, `PARTICOES=1,2 python -m churn cv ft`). Os pesos do TabPFN v2 são baixados do Hugging
Face no primeiro uso. Em CPU (i5-11400H, 6 núcleos), um treino vai de 0,6 s (XGBoost) a 46 s (FT-Transformer), e o TabPFN
leva cerca de 12 minutos para prever cada partição.

Reprodutibilidade: num clone limpo, logística, árvore, XGBoost e MLP + PLE refeitos do zero na primeira partição dão a
mesma AP gravada. Nas redes, o número de threads do PyTorch muda o resultado na terceira casa (a MLP da primeira partição
faz 0,949 com 6 threads e 0,948 com 1). O FT-Transformer, a retirada de componentes, a capacidade e as etapas `curva` e
`ablacao` da MLP + PLE rodaram com `OMP_NUM_THREADS=1`; o resto, com 6 threads.

## Estrutura

| Pasta | Conteúdo |
| --- | --- |
| `churn/dados.py` | carga conferida por SHA-256, divisão, pré-processamento, codificação PLE |
| `churn/modelos.py` | MLP e FT-Transformer em PyTorch, TabPFN, referências clássicas e grades de hiperparâmetros |
| `churn/protocolo.py` | validação cruzada aninhada, curva, ablação, regularização, teste |
| `churn/metricas.py` | limiar por F2, calibração, bootstrap |
| `churn/resumo.py`, `churn/figuras.py` | números e figuras do relatório |
| `dados/` | `BankChurners.csv` |
| `resultados/` | um JSON por modelo e partição, com as previsões; `resumo.json` reúne tudo |
| `figuras/` | as figuras do relatório, geradas por `python -m churn figuras` |
| `testes/` | 11 verificações do protocolo |

## Dados

[Credit Card customers](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers), Sakshi Goyal, Kaggle,
licença CC0 (domínio público). SHA-256 `c91b525a2a6755a1b0b80dad1d0d008ca97ec4df34552c8f47ffa12b6184b779`.

## Uso de IA generativa

Conforme a política do plano de ensino: o Claude (Anthropic) foi usado para auxiliar com conceitos não vistos em aula
(TabPFN, PLE e FT-Transformer), na programação dos experimentos e das figuras, e na redação do relatório, dos slides e do
roteiro do vídeo. O vídeo foi gravado com a voz do autor.
