"""Parâmetros do projeto. Os que afetam a avaliação entram no hash que trava o teste final."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

RAIZ = Path(os.environ.get("PREVISAO_RAIZ", Path(__file__).resolve().parents[2]))
DADOS = RAIZ / "data"
RELATORIOS = RAIZ / "reports"
AMOSTRA = RAIZ / "sample_data"

URL_DADOS = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
SHA256_DADOS = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"

HORIZONTE = 4
N_PRODUTOS = 50
# Seleção de produtos, refeita em cada origem só com o passado.
JANELA_SELECAO = 26
JANELA_ATIVIDADE = 13
MIN_SEMANAS_COM_VENDA = 8

# Semanas numeradas a partir de 0 (2009-12-07). As 12 últimas são o teste final.
SEMANAS_TESTE = 12
N_JANELAS_VALIDACAO = 8
PASSO = HORIZONTE  # cada semana é avaliada uma única vez

COBERTURA = 0.80

# Treino do LightGBM
SEMANAS_TREINO = 52
N_PRODUTOS_TREINO = 150
SEMENTE = 42
LGBM = {
    "n_estimators": 150,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 5.0,
}
# Tweedie estima a média; L1 estima a mediana, que em vendas assimétricas fica abaixo da média.
LGBM_OBJETIVO = "tweedie"
LGBM_MEDIANA = {"objetivo": "regression_l1", "n_estimators": 75}
MEDIA_MOVEL = 8

# O app usa o menor WAPE da validação entre os modelos com viés de até 10%. Só o WAPE premiaria
# modelos que subestimam de forma sistemática, o pior erro para quem repõe estoque.
VIES_MAXIMO = 0.10


def hash_config() -> str:
    """Identifica os parâmetros congelados antes do teste final.

    Mudanças no código (features, limpeza, modelos) não alteram o hash: para elas, a garantia é o
    histórico do Git, em que a validação foi registrada antes do teste.
    """
    chaves = [
        "SHA256_DADOS",
        "HORIZONTE",
        "N_PRODUTOS",
        "JANELA_SELECAO",
        "JANELA_ATIVIDADE",
        "MIN_SEMANAS_COM_VENDA",
        "SEMANAS_TESTE",
        "N_JANELAS_VALIDACAO",
        "PASSO",
        "COBERTURA",
        "SEMANAS_TREINO",
        "N_PRODUTOS_TREINO",
        "SEMENTE",
        "LGBM",
        "LGBM_OBJETIVO",
        "LGBM_MEDIANA",
        "MEDIA_MOVEL",
        "VIES_MAXIMO",
    ]
    conteudo = json.dumps({c: globals()[c] for c in chaves}, sort_keys=True)
    return hashlib.sha256(conteudo.encode()).hexdigest()[:12]
