"""Sugestão de compra pela política de revisão periódica (estoque-alvo)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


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
