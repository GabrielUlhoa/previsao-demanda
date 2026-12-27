"""WAPE, MAE e viés."""

from __future__ import annotations

import numpy as np
import pandas as pd


def resumir(d: pd.DataFrame) -> pd.Series:
    """Viés positivo = previsão acima do realizado. WAPE e viés são frações do volume vendido."""
    erro = d["previsto"] - d["real"]
    volume = d["real"].sum()
    return pd.Series(
        {
            "wape": erro.abs().sum() / volume if volume else np.nan,
            "mae": erro.abs().mean(),
            "vies": erro.sum() / volume if volume else np.nan,
            "n": len(d),
        }
    )


def tabela(previsoes: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    linhas = [
        dict(zip(por, chave, strict=True)) | resumir(g).to_dict()
        for chave, g in previsoes.groupby(por, sort=True)
    ]
    return pd.DataFrame(linhas).astype({"n": int})


def diferenca_wape(
    previsoes: pd.DataFrame, modelo: str, referencia: str, repeticoes: int = 2000
) -> dict[str, float]:
    """WAPE(modelo) - WAPE(referência), com IC de 95% por bootstrap de produtos.

    Reamostram-se produtos inteiros porque os erros de um mesmo produto são correlacionados.
    O intervalo não cobre a incerteza de ter poucas janelas de tempo.
    """
    d = previsoes[previsoes["modelo"].isin([modelo, referencia])]
    d = d.assign(erro=(d["previsto"] - d["real"]).abs())
    erro = d.pivot_table(index="codigo", columns="modelo", values="erro", aggfunc="sum")
    volume = d[d["modelo"] == modelo].groupby("codigo")["real"].sum().reindex(erro.index)
    dif = (erro[modelo] - erro[referencia]).to_numpy()
    vol = volume.to_numpy(float)
    sorteio = np.random.default_rng(0).integers(0, len(dif), size=(repeticoes, len(dif)))
    amostras = dif[sorteio].sum(axis=1) / vol[sorteio].sum(axis=1)
    inferior, superior = np.quantile(amostras, [0.025, 0.975])
    return {
        "diferenca": float(dif.sum() / vol.sum()),
        "ic95_inferior": float(inferior),
        "ic95_superior": float(superior),
    }
