"""Sugestão de compra pela política de revisão periódica (estoque-alvo)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .intervalos import erros_acumulados as calcular_erros


@dataclass(frozen=True)
class Sugestao:
    demanda_prevista: float
    estoque_seguranca: float
    estoque_alvo: float
    posicao: float
    comprar: int


def sugerir(
    previsao_semanal: np.ndarray,
    erros_acumulados: np.ndarray,
    escala: float,
    nivel_servico: float,
    prazo_semanas: int,
    revisao_semanas: int,
    estoque_atual: float,
    em_pedido: float = 0,
    lote: int = 1,
    ajuste_demanda: float = 0.0,
) -> Sugestao:
    """Cobre a demanda do prazo de entrega mais o intervalo entre compras.

    ``erros_acumulados`` são erros normalizados históricos da soma de ``prazo + revisão`` semanas.
    ``ajuste_demanda`` (ex.: 0,10) corrige a previsão para demanda não registrada em rupturas.
    """
    periodo = prazo_semanas + revisao_semanas
    if not 1 <= periodo <= len(previsao_semanal):
        raise ValueError(f"prazo + revisão deve ficar entre 1 e {len(previsao_semanal)} semanas")
    if not 0.5 <= nivel_servico < 1:
        raise ValueError("nível de serviço deve ficar entre 0,5 e 1")
    if lote < 1 or estoque_atual < 0 or em_pedido < 0:
        raise ValueError("lote deve ser >= 1 e estoques não podem ser negativos")
    fator = 1 + ajuste_demanda
    demanda = float(np.sum(previsao_semanal[:periodo])) * fator
    seguranca = max(0.0, float(np.quantile(erros_acumulados, nivel_servico)) * escala * fator)
    alvo = demanda + seguranca
    posicao = estoque_atual + em_pedido
    falta = max(0.0, alvo - posicao)
    # round evita que um resíduo de ponto flutuante vire um lote a mais
    comprar = math.ceil(round(falta / lote, 9)) * lote
    return Sugestao(demanda, seguranca, alvo, posicao, comprar)


def atendimento_historico(avaliadas: pd.DataFrame, nivel_servico: float) -> pd.DataFrame:
    """Com que frequência o estoque-alvo teria coberto as vendas, por origem e semanas cobertas.

    Em cada origem, o quantil usa só janelas já concluídas, como na vida real.
    """
    erros = calcular_erros(avaliadas)
    linhas = []
    for (origem, h), atual in erros.groupby(["origem", "h"]):
        concluida = erros["origem"] + config.HORIZONTE <= origem
        passado = erros.loc[concluida & (erros["h"] == h), "erro_acumulado"]
        if passado.empty:
            continue
        folga = max(0.0, float(np.quantile(passado, nivel_servico)))
        linhas.append(
            {
                "nivel_servico": nivel_servico,
                "semanas_cobertas": h,
                "origem": origem,
                "atendimento": (atual["erro_acumulado"] <= folga).mean(),
            }
        )
    return pd.DataFrame(linhas)
