"""Validação temporal com janelas deslizantes. Nada é embaralhado."""

from __future__ import annotations

import pandas as pd

from . import config
from .features import escala, selecionar_produtos
from .modelos import MODELOS, Modelo, prever


def origens(n_semanas: int, etapa: str) -> list[int]:
    """Origens de cada etapa. A validação termina antes da primeira semana de teste."""
    primeiro_teste = n_semanas - config.SEMANAS_TESTE
    if etapa == "teste":
        return list(range(primeiro_teste - 1, n_semanas - config.HORIZONTE, config.PASSO))
    if etapa == "validacao":
        ultima = primeiro_teste - config.HORIZONTE - 1
        return [ultima - config.PASSO * i for i in reversed(range(config.N_JANELAS_VALIDACAO))]
    raise ValueError(etapa)


def avaliar(
    painel: pd.DataFrame, lista: list[int], modelos: dict[str, Modelo] | None = None
) -> pd.DataFrame:
    """Previsões fora da amostra em formato longo, com o realizado ao lado."""
    blocos = []
    for o in lista:
        produtos = selecionar_produtos(painel, o, config.N_PRODUTOS)
        esc = escala(painel, o, produtos)
        real = painel[produtos].iloc[o + 1 : o + 1 + config.HORIZONTE]
        for nome, modelo in (modelos or MODELOS).items():
            previsto = prever(modelo, painel, o, produtos)
            for h in range(1, config.HORIZONTE + 1):
                blocos.append(
                    pd.DataFrame(
                        {
                            "modelo": nome,
                            "origem": o,
                            "h": h,
                            "semana": real.index[h - 1],
                            "codigo": produtos,
                            "real": real.iloc[h - 1].to_numpy(),
                            "previsto": previsto[h - 1],
                            "escala": esc,
                        }
                    )
                )
    return pd.concat(blocos, ignore_index=True)
