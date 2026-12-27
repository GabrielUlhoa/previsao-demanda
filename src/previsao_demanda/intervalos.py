"""Intervalos empíricos (conformais) a partir dos erros de previsões passadas fora da amostra.

Para cada modelo e horizonte, guardam-se os erros (real - previsto) / escala das janelas
anteriores. Na origem ``o`` só entram janelas cujas 4 semanas já tinham sido observadas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _quantil(valores: np.ndarray, q: float) -> float:
    """Quantil com a correção de amostra finita do método conformal."""
    n = len(valores)
    if q >= 0.5:
        return float(np.quantile(valores, min(1.0, q * (n + 1) / n), method="higher"))
    return float(-np.quantile(-valores, min(1.0, (1 - q) * (n + 1) / n), method="higher"))


def aplicar(previsoes: pd.DataFrame, cobertura: float = config.COBERTURA) -> pd.DataFrame:
    """Acrescenta ``inferior`` e ``superior``. Sem janela anterior concluída, ficam NaN."""
    d = previsoes.copy()
    d["inferior"], d["superior"] = np.nan, np.nan
    erro = (d["real"] - d["previsto"]) / d["escala"]
    alfa = (1 - cobertura) / 2
    for (_, h, o), alvo in d.groupby(["modelo", "h", "origem"]):
        nome = alvo["modelo"].iloc[0]
        conhecidas = (d["modelo"] == nome) & (d["h"] == h) & (d["origem"] + config.HORIZONTE <= o)
        passado = erro[conhecidas].dropna().to_numpy()
        # Com uma única janela enviesada, a previsão pontual pode ficar fora do próprio intervalo.
        if len(passado) < 30:
            continue
        inferior = alvo["previsto"] + _quantil(passado, alfa) * alvo["escala"]
        superior = alvo["previsto"] + _quantil(passado, 1 - alfa) * alvo["escala"]
        d.loc[alvo.index, "inferior"] = inferior.clip(lower=0)
        d.loc[alvo.index, "superior"] = superior.clip(lower=0)
    return d


def cobertura(previsoes: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    d = previsoes.dropna(subset=["inferior"])
    d = d.assign(
        cobertura=(d["real"] >= d["inferior"]) & (d["real"] <= d["superior"]),
        largura=(d["superior"] - d["inferior"]) / d["escala"],
        acima=d["real"] > d["superior"],
        abaixo=d["real"] < d["inferior"],
    )
    return d.groupby(por)[["cobertura", "abaixo", "acima", "largura"]].mean().reset_index()


def erros_acumulados(previsoes: pd.DataFrame) -> pd.DataFrame:
    """Erro normalizado da SOMA das semanas 1..h, usado no estoque de segurança.

    Somar os limites semanais superestimaria o risco, pois os erros se compensam em parte.
    """
    d = previsoes.sort_values(["modelo", "origem", "codigo", "h"]).copy()
    d["erro"] = (d["real"] - d["previsto"]) / d["escala"]
    d["erro_acumulado"] = d.groupby(["modelo", "origem", "codigo"])["erro"].cumsum()
    return d[["modelo", "origem", "codigo", "h", "erro_acumulado"]].reset_index(drop=True)
