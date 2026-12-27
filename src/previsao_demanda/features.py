"""Seleção de produtos e features, sempre calculadas em uma ORIGEM de previsão.

A origem ``o`` é a posição da última semana conhecida. As funções recortam ``painel[: o + 1]``
antes de qualquer conta: nenhuma semana posterior entra em feature, escala ou seleção.
Do futuro só se usa o calendário, que é conhecido com antecedência.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

LAGS = 8
MEDIAS = (4, 8, 13, 26)

# Feriados bancários da Inglaterra que caem em dia útil no período dos dados.
FERIADOS = pd.to_datetime(
    [
        "2009-12-25", "2009-12-28", "2010-01-01", "2010-04-02", "2010-04-05", "2010-05-03",
        "2010-05-31", "2010-08-30", "2010-12-27", "2010-12-28", "2011-01-03", "2011-04-22",
        "2011-04-25", "2011-04-29", "2011-05-02", "2011-05-30", "2011-08-29", "2011-12-26",
        "2011-12-27", "2012-01-02",
    ]
)  # fmt: skip


def selecionar_produtos(painel: pd.DataFrame, origem: int, n: int) -> list[str]:
    """Os ``n`` mais vendidos em unidades nas últimas semanas, entre os que seguem ativos."""
    passado = painel.iloc[: origem + 1]
    volume = passado.iloc[-config.JANELA_SELECAO :].sum()
    ativas = (passado.iloc[-config.JANELA_ATIVIDADE :] > 0).sum()
    volume = volume[ativas >= config.MIN_SEMANAS_COM_VENDA]
    ordem = volume.reset_index()
    ordem.columns = ["codigo", "volume"]
    ordem = ordem.sort_values(["volume", "codigo"], ascending=[False, True])
    return ordem["codigo"].head(n).tolist()


def escala(painel: pd.DataFrame, origem: int, produtos: list[str]) -> np.ndarray:
    """Nível recente de cada produto (média de 13 semanas), usado para normalizar."""
    recente = painel[produtos].iloc[max(0, origem - 12) : origem + 1].to_numpy(float)
    return np.maximum(recente.mean(axis=0), 1.0)


def semana_fechada(segunda: pd.Timestamp) -> bool:
    """Semana entre Natal e Ano-Novo: a loja não faturou nada nela nos dois anos."""
    return (segunda.month == 12 and segunda.day >= 26) or (segunda.month == 1 and segunda.day == 1)


def calendario(segunda: pd.Timestamp) -> dict[str, float]:
    ano = segunda.day_of_year / 365.25 * 2 * np.pi
    natal = pd.Timestamp(year=segunda.year, month=12, day=25)
    dias = pd.date_range(segunda, periods=7)
    return {
        "mes": segunda.month,
        "ano_sen": np.sin(ano),
        "ano_cos": np.cos(ano),
        "semanas_ate_natal": (natal - segunda).days // 7,
        "feriados": int(dias.isin(FERIADOS).sum()),
        "fechada": int(semana_fechada(segunda)),
    }


def features_na_origem(
    painel: pd.DataFrame, origem: int, produtos: list[str], horizonte: int = config.HORIZONTE
) -> pd.DataFrame:
    """Uma linha por produto e passo ``h``. Valores de venda são divididos pela escala."""
    passado = painel.iloc[: origem + 1]
    y = passado[produtos].to_numpy(float)
    total = passado.to_numpy(float).sum(axis=1)
    esc = escala(passado, origem, produtos)
    y_rel = y / esc

    base: dict[str, np.ndarray] = {}
    for lag in range(LAGS):
        base[f"lag_{lag}"] = y_rel[-1 - lag] if len(y) > lag else np.full(len(produtos), np.nan)
    for janela in MEDIAS:
        base[f"media_{janela}"] = y_rel[-janela:].mean(axis=0)
    base["mediana_8"] = np.median(y_rel[-8:], axis=0)
    base["desvio_8"] = y_rel[-8:].std(axis=0)
    base["maximo_13"] = y_rel[-13:].max(axis=0)
    base["fracao_zeros_13"] = (y[-13:] == 0).mean(axis=0)
    base["log_escala"] = np.log(esc)
    vendeu = y > 0
    base["idade"] = np.where(vendeu.any(axis=0), len(y) - vendeu.argmax(axis=0), 0)
    base["idade"] = np.minimum(base["idade"], 52)
    base["ritmo_total"] = np.full(len(produtos), total[-4:].mean() / max(total[-13:].mean(), 1.0))

    blocos = []
    n = len(produtos)
    for h in range(1, horizonte + 1):
        alvo = painel.index[0] + pd.Timedelta(weeks=origem + h)
        colunas = {"origem": np.full(n, origem), "h": np.full(n, h)} | base
        colunas |= {nome: np.full(n, valor) for nome, valor in calendario(alvo).items()}
        # Mesma semana do ano anterior, já conhecida na origem porque h < 52.
        ano_antes = origem + h - 52
        if ano_antes >= 1:
            vizinhas = slice(ano_antes - 1, ano_antes + 2)
            nivel = total[max(0, origem - 52 - 7) : max(1, origem - 52 + 1)].mean()
            colunas["ano_antes"] = y_rel[vizinhas].mean(axis=0)
            colunas["indice_ano_antes"] = np.full(n, total[vizinhas].mean() / max(nivel, 1.0))
        else:
            colunas["ano_antes"] = np.full(n, np.nan)
            colunas["indice_ano_antes"] = np.full(n, np.nan)
        colunas["escala"] = esc
        blocos.append(colunas)
    juntas = {nome: np.concatenate([b[nome] for b in blocos]) for nome in blocos[0]}
    return pd.DataFrame({"codigo": np.tile(np.array(produtos, dtype=object), horizonte)} | juntas)


NAO_FEATURES = ("codigo", "origem", "escala", "alvo")


def colunas_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NAO_FEATURES]


def conjunto_treino(
    painel: pd.DataFrame, origem: int, semanas: int, n_produtos: int
) -> pd.DataFrame:
    """Exemplos cujo alvo já era conhecido em ``origem``, na janela deslizante de treino."""
    primeira = max(12, origem - semanas - config.HORIZONTE + 1)
    blocos = []
    for o in range(primeira, origem):
        produtos = selecionar_produtos(painel, o, n_produtos)
        if not produtos:
            continue
        bloco = features_na_origem(painel, o, produtos)
        bloco = bloco[(o + bloco["h"] <= origem) & (o + bloco["h"] > origem - semanas)].copy()
        colunas = painel.columns.get_indexer(bloco["codigo"])
        bloco["alvo"] = painel.to_numpy()[o + bloco["h"].to_numpy(), colunas] / bloco["escala"]
        blocos.append(bloco)
    return pd.concat(blocos, ignore_index=True)
