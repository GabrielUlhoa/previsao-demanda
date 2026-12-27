"""Referências, modelo estatístico e LightGBM com a mesma interface.

Cada modelo recebe (painel, origem, produtos) e devolve uma matriz horizonte x produtos.
O painel é recortado na origem antes do ajuste.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import config
from .features import colunas_features, conjunto_treino, features_na_origem, semana_fechada

H = config.HORIZONTE
Modelo = Callable[[pd.DataFrame, int, list[str]], np.ndarray]


def ultimo_valor(painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    return np.tile(painel[produtos].iloc[origem].to_numpy(float), (H, 1))


def media_movel(
    painel: pd.DataFrame, origem: int, produtos: list[str], janela: int = config.MEDIA_MOVEL
) -> np.ndarray:
    recente = painel[produtos].iloc[max(0, origem + 1 - janela) : origem + 1]
    return np.tile(recente.mean().to_numpy(float), (H, 1))


def sazonal_anual(painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    """Mesma semana do ano anterior. Produto ainda não vendido há um ano usa a média móvel."""
    y = painel[produtos].iloc[: origem + 1].to_numpy(float)
    saida = media_movel(painel, origem, produtos)
    for h in range(1, H + 1):
        ref = origem + h - 52
        if ref >= 0:
            existia = (y[: ref + 1] > 0).any(axis=0)
            saida[h - 1, existia] = y[ref, existia]
    return saida


def suavizacao_exponencial(painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    """ETS com tendência amortecida por produto, em log(1+y) para conter pedidos atípicos.

    Sem componente sazonal: estimar 52 índices exigiria ao menos dois ciclos completos.
    """
    saida = media_movel(painel, origem, produtos)
    for j, codigo in enumerate(produtos):
        y = painel[codigo].iloc[: origem + 1].to_numpy(float)
        y = y[np.argmax(y > 0) :]
        if len(y) < 10:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ajuste = ExponentialSmoothing(
                np.log1p(y), trend="add", damped_trend=True, initialization_method="estimated"
            ).fit()
            previsto = np.expm1(ajuste.forecast(H))
        if np.isfinite(previsto).all():
            # Limita extrapolações da tendência ao maior valor já observado.
            saida[:, j] = np.clip(previsto, 0, y.max())
    return saida


def treinar_lightgbm(
    painel: pd.DataFrame, origem: int, objetivo: str = config.LGBM_OBJETIVO, **params
) -> tuple[lgb.LGBMRegressor, list[str]]:
    treino = conjunto_treino(painel, origem, config.SEMANAS_TREINO, config.N_PRODUTOS_TREINO)
    colunas = colunas_features(treino)
    modelo = lgb.LGBMRegressor(
        objective=objetivo,
        random_state=config.SEMENTE,
        n_jobs=1,  # em máquina ocupada, várias threads atrasam mais do que ajudam
        deterministic=True,
        force_row_wise=True,
        verbosity=-1,
        **(config.LGBM | params),
    )
    # Peso = escala: erro em produto de alto volume pesa mais, como no WAPE.
    modelo.fit(treino[colunas], treino["alvo"], sample_weight=treino["escala"])
    return modelo, colunas


def lightgbm_global(
    painel: pd.DataFrame,
    origem: int,
    produtos: list[str],
    objetivo: str = config.LGBM_OBJETIVO,
    **params,
) -> np.ndarray:
    """Um único modelo para todos os produtos e horizontes (previsão direta, sem recursão)."""
    modelo, colunas = treinar_lightgbm(painel, origem, objetivo, **params)
    x = features_na_origem(painel, origem, produtos)
    previsto = np.maximum(modelo.predict(x[colunas]), 0) * x["escala"].to_numpy()
    return previsto.reshape(H, len(produtos))


def lightgbm_mediana(painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    return lightgbm_global(painel, origem, produtos, **config.LGBM_MEDIANA)


MODELOS: dict[str, Modelo] = {
    "ultimo_valor": ultimo_valor,
    "media_movel": media_movel,
    "sazonal_anual": sazonal_anual,
    "ets": suavizacao_exponencial,
    "lightgbm": lightgbm_global,
    "lightgbm_mediana": lightgbm_mediana,
}
REFERENCIAS = ("ultimo_valor", "media_movel", "sazonal_anual")
NOMES = {
    "ultimo_valor": "Último valor",
    "media_movel": f"Média móvel ({config.MEDIA_MOVEL} sem.)",
    "sazonal_anual": "Mesma semana do ano anterior",
    "ets": "ETS (suavização exponencial)",
    "lightgbm": "LightGBM (média, Tweedie)",
    "lightgbm_mediana": "LightGBM (mediana, L1)",
}


def prever(modelo: Modelo, painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    """Recorta o painel na origem e zera semanas em que a loja não opera."""
    previsto = modelo(painel.iloc[: origem + 1], origem, produtos)
    for h in range(1, H + 1):
        if semana_fechada(painel.index[0] + pd.Timedelta(weeks=origem + h)):
            previsto[h - 1] = 0.0
    return previsto
