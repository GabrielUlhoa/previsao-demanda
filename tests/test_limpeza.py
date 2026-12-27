import pandas as pd
import pytest

from previsao_demanda.limpeza import descricoes, limpar, montar_painel, semanas_completas

COLUNAS = ["fatura", "codigo", "descricao", "quantidade", "data", "preco", "cliente", "pais", "aba"]


def bruto(*linhas):
    """Cada linha: fatura, código, quantidade, data, preço, cliente[, aba]."""
    completas = [
        (f, c, "item", q, pd.Timestamp(d), p, cli, "UK", aba[0] if aba else 0)
        for f, c, q, d, p, cli, *aba in linhas
    ]
    return pd.DataFrame(completas, columns=COLUNAS)


def test_remove_linhas_que_nao_sao_venda():
    d = bruto(
        ("1", "12345a ", 5, "2010-01-04", 1.0, 1.0),
        ("2", "POST", 1, "2010-01-04", 9.0, 1.0),
        ("3", "gift_0001_20", 1, "2010-01-04", 20.0, 1.0),
        ("4", "12345", -7, "2010-01-04", 0.0, None),
        ("5", "12345", 7, "2010-01-04", 0.0, None),
        ("A6", "B", 1, "2010-01-04", -100.0, None),
    )
    vendas, _ = limpar(d)
    assert vendas[["codigo", "quantidade"]].to_numpy().tolist() == [["12345A", 5]]


def test_linhas_identicas_contam_uma_vez():
    linha = ("1", "12345", 5, "2010-01-04", 1.0, 1.0)
    assert limpar(bruto(linha, linha))[0]["quantidade"].sum() == 5


def test_periodo_repetido_entre_abas_conta_uma_vez():
    d = bruto(
        ("1", "12345", 5, "2010-11-30", 1.0, 1.0, 0),
        ("2", "12345", 3, "2010-12-02", 1.0, 1.0, 0),
        ("2", "12345", 3, "2010-12-02", 1.0, 1.0, 1),
        ("3", "12345", 4, "2010-12-01", 1.0, 1.0, 1),
    )
    assert limpar(d)[0]["quantidade"].sum() == 12


@pytest.mark.parametrize(
    ("data_cancelamento", "cliente", "esperado"),
    [
        ("2010-01-06", 1.0, 70),  # mesma semana: abate
        ("2010-01-12", 1.0, 100),  # semana seguinte: devolução, a demanda existiu
        ("2010-01-06", 2.0, 100),  # outro cliente
        ("2010-01-06", None, 100),  # sem cliente não há como ligar à venda
        ("2010-01-04", 1.0, 100),  # anterior à venda
    ],
)
def test_cancelamento_so_abate_venda_anterior_da_mesma_semana(data_cancelamento, cliente, esperado):
    d = bruto(
        ("1", "12345", 100, "2010-01-05", 1.0, 1.0),
        ("C2", "12345", -30, data_cancelamento, 1.0, cliente),
    )
    assert limpar(d)[0]["quantidade"].sum() == esperado


def test_cancelamento_consome_varias_vendas_sem_ficar_negativo():
    d = bruto(
        ("1", "12345", 10, "2010-01-04", 1.0, 1.0),
        ("2", "12345", 10, "2010-01-05", 1.0, 1.0),
        ("C3", "12345", -15, "2010-01-06", 1.0, 1.0),
        ("C4", "12345", -99, "2010-01-07", 1.0, 1.0),
        ("5", "12345", 8, "2010-01-08", 1.0, 1.0),
    )
    vendas, _ = limpar(d)
    assert vendas["quantidade"].tolist() == [8]


def test_semanas_completas_descarta_pontas():
    # terça 2009-12-01 a sexta 2011-12-09, como na base real
    semanas = semanas_completas(pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09"))
    assert (semanas[0], semanas[-1]) == (pd.Timestamp("2009-12-07"), pd.Timestamp("2011-11-28"))
    exatas = semanas_completas(pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-10 15:00"))
    assert list(exatas) == [pd.Timestamp("2010-01-04")]


def test_painel_preenche_com_zero_inclusive_semana_sem_nenhuma_venda():
    d = bruto(
        ("1", "12345", 5, "2010-01-04", 1.0, 1.0),
        ("2", "54321", 6, "2010-01-19", 1.0, 1.0),
    )
    vendas, _ = limpar(d)
    painel = montar_painel(vendas, pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-24"))
    assert painel["12345"].tolist() == [5, 0, 0]
    assert painel["54321"].tolist() == [0, 0, 6]


def test_descricao_mais_frequente():
    d = pd.DataFrame({"codigo": ["1"] * 3, "descricao": ["CANECA ", "CANECA", "quebrada"]})
    assert descricoes(d)["1"] == "CANECA"
