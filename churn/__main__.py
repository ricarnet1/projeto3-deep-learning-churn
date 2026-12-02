# -*- coding: utf-8 -*-
"""Linha de comando: python -m churn <etapa>.

    cv              validação cruzada aninhada de todos os modelos
    conjunto        média de 5 sementes das MLPs
    regularizacao   retirada de componentes e variação de capacidade da MLP
    curva           curva de aprendizado (100 a 2.500 clientes)
    ablacao         validação cruzada sem as 4 variáveis de transação
    tempos          tempo de um treino e de uma previsão de cada modelo
    final tabpfn    modelo escolhido, conjunto de teste
    figuras         refaz figuras e tabelas a partir de resultados/

Etapas já calculadas são lidas de resultados/ e não rodam de novo.
"""
import sys
import warnings

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def principal():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    etapa, args = sys.argv[1], sys.argv[2:]
    if etapa == "figuras":
        from .figuras import gerar
        return gerar()
    from . import protocolo as p
    if etapa == "cv":
        p.etapa_cv(nomes=args or None)
    elif etapa == "conjunto":
        p.etapa_conjunto(args or ("mlp", "mlp_ple"))
    elif etapa == "regularizacao":
        p.etapa_regularizacao(args or None)
    elif etapa == "curva":
        p.etapa_curva(args or None)
    elif etapa == "ablacao":
        p.etapa_ablacao(args or None)
    elif etapa == "tempos":
        p.etapa_tempos()
    elif etapa == "final":
        p.etapa_final(args[0])
    else:
        raise SystemExit(__doc__)


principal()
