"""Regras de limpeza e montagem do painel semanal.

Cada regra registra quantas linhas e unidades afetou, para auditoria.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

# Produto = 5 dígitos e até 2 letras (variação de cor/tamanho). Fora disso há frete, taxas,
# ajustes, vales, testes e alguns poucos itens DCGS de volume desprezível.
PADRAO_PRODUTO = r"\d{5}[A-Z]{0,2}"


def inicio_da_semana(datas: pd.Series) -> pd.Series:
    """Segunda-feira da semana de cada data."""
    dia = datas.dt.normalize()
    return dia - pd.to_timedelta(dia.dt.day_of_week, unit="D")


def abater_cancelamentos(vendas: pd.DataFrame, cancelamentos: pd.DataFrame) -> pd.Series:
    """Quantidade das vendas após abater cancelamentos feitos na MESMA semana.

    Um cancelamento só abate vendas anteriores do mesmo cliente e produto, da mais recente para a
    mais antiga. Cancelamentos de semanas anteriores são devoluções: a demanda existiu, e reescrever
    uma semana passada usaria informação que não era conhecida na época.
    """
    restante = vendas["quantidade"].to_dict()
    fila: dict[tuple, list] = defaultdict(list)
    canc = cancelamentos.dropna(subset=["cliente"]).sort_values("data", kind="stable")
    chaves = set(zip(canc["cliente"], canc["codigo"], canc["semana"], strict=True))
    candidatas = vendas.sort_values("data", kind="stable")
    for idx, cli, cod, sem, data in zip(
        candidatas.index,
        candidatas["cliente"],
        candidatas["codigo"],
        candidatas["semana"],
        candidatas["data"],
        strict=True,
    ):
        if (cli, cod, sem) in chaves:
            fila[(cli, cod, sem)].append((data, idx))
    for cli, cod, sem, data, qtd in zip(
        canc["cliente"],
        canc["codigo"],
        canc["semana"],
        canc["data"],
        -canc["quantidade"],
        strict=True,
    ):
        for data_venda, idx in reversed(fila.get((cli, cod, sem), [])):
            if qtd <= 0:
                break
            if data_venda <= data:
                abate = min(qtd, restante[idx])
                restante[idx] -= abate
                qtd -= abate
    return pd.Series(restante, dtype="int64").reindex(vendas.index)


def limpar(bruto: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve as vendas válidas e o relatório com o efeito de cada regra."""
    d = bruto.copy()
    regras: list[dict] = []

    def registrar(regra: str, afetadas: pd.DataFrame, unidades: float | None = None) -> None:
        unid = afetadas["quantidade"].sum() if unidades is None else unidades
        regras.append({"regra": regra, "linhas": len(afetadas), "unidades": int(unid)})

    def remover(regra: str, mascara: pd.Series) -> None:
        nonlocal d
        registrar(regra, d[mascara])
        d = d[~mascara]

    registrar("0. Linhas brutas", d)
    if (d["aba"] == 1).any():
        inicio_aba2 = d.loc[d["aba"] == 1, "data"].min()
        remover(
            "1. Período repetido nas duas abas (mantida a segunda)",
            (d["aba"] == 0) & (d["data"] >= inicio_aba2),
        )
    d = d.drop(columns="aba")
    d["codigo"] = d["codigo"].str.strip().str.upper()
    remover("2. Linhas idênticas dentro da mesma fatura", d.duplicated())
    remover("3. Código que não é produto", ~d["codigo"].str.fullmatch(PADRAO_PRODUTO))

    d["semana"] = inicio_da_semana(d["data"])
    eh_cancelamento = d["fatura"].str.upper().str.startswith("C")
    cancelamentos = d[eh_cancelamento & (d["quantidade"] < 0)]
    remover("4. Faturas de cancelamento/devolução (prefixo C)", eh_cancelamento)
    remover("5. Quantidade <= 0 fora de cancelamento (baixas e ajustes)", d["quantidade"] <= 0)
    remover("6. Preço <= 0 (brindes, amostras e correções)", d["preco"] <= 0)

    liquida = abater_cancelamentos(d, cancelamentos)
    alteradas = liquida != d["quantidade"]
    registrar(
        "7. Vendas abatidas por cancelamento na mesma semana",
        d[alteradas],
        (d["quantidade"] - liquida).sum(),
    )
    d["quantidade"] = liquida
    d = d[d["quantidade"] > 0]
    registrar("8. Vendas válidas", d)
    return d.reset_index(drop=True), pd.DataFrame(regras)


def semanas_completas(inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DatetimeIndex:
    """Segundas-feiras das semanas cobertas por inteiro (segunda a domingo) pelos dados."""
    primeira = inicio.normalize()
    primeira += pd.Timedelta(days=(7 - primeira.weekday()) % 7)
    ultimo_dia = fim.normalize()
    ultima = ultimo_dia - pd.Timedelta(days=ultimo_dia.weekday())
    if ultimo_dia.weekday() != 6:
        ultima -= pd.Timedelta(days=7)
    return pd.date_range(primeira, ultima, freq="7D", name="semana")


def montar_painel(vendas: pd.DataFrame, inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    """Painel semanas x produtos em unidades. Semana sem venda vale zero."""
    semanas = semanas_completas(inicio, fim)
    painel = vendas.pivot_table(
        index="semana", columns="codigo", values="quantidade", aggfunc="sum", fill_value=0
    )
    painel = painel.reindex(semanas, fill_value=0)
    return painel.loc[:, painel.sum() > 0].astype(np.int64)


def descricoes(vendas: pd.DataFrame) -> pd.Series:
    """Descrição mais frequente de cada código."""
    d = vendas.dropna(subset=["descricao"])
    d = d.assign(descricao=d["descricao"].str.strip().str.replace(r"\s+", " ", regex=True))
    contagem = d.groupby(["codigo", "descricao"]).size().reset_index(name="n")
    contagem = contagem.sort_values(["codigo", "n", "descricao"], ascending=[True, False, True])
    return contagem.drop_duplicates("codigo").set_index("codigo")["descricao"]
