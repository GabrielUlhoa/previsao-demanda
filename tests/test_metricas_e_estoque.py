import numpy as np
import pandas as pd
import pytest

from previsao_demanda.cli import escolher
from previsao_demanda.estoque import sugerir
from previsao_demanda.intervalos import aplicar, cobertura, erros_acumulados
from previsao_demanda.metricas import diferenca_wape, resumir, tabela


def test_metricas_calculadas_a_mao():
    d = pd.DataFrame({"real": [10, 0, 30], "previsto": [12, 5, 20]})
    r = resumir(d)
    assert r["wape"] == pytest.approx(17 / 40)
    assert r["mae"] == pytest.approx(17 / 3)
    assert r["vies"] == pytest.approx(-3 / 40)


def test_volume_zero_nao_divide_por_zero():
    d = pd.DataFrame({"codigo": ["a"], "real": [0], "previsto": [3]})
    t = tabela(d, ["codigo"])
    assert np.isnan(t["wape"].iloc[0])
    assert t["mae"].iloc[0] == 3


def test_cobertura_proxima_da_nominal_quando_erros_sao_estaveis():
    rng = np.random.default_rng(1)
    d = pd.concat(
        pd.DataFrame(
            {"modelo": "m", "origem": o, "h": 1, "codigo": range(4000), "escala": 50.0,
             "previsto": 500.0, "real": 500 + 50 * rng.normal(size=4000)}
        )
        for o in (50, 54, 58)
    ).reset_index(drop=True)  # fmt: skip
    assert cobertura(aplicar(d, 0.8), ["modelo"])["cobertura"].iloc[0] == pytest.approx(
        0.8, abs=0.05
    )


def test_erro_acumulado_compensa_sinais():
    d = pd.DataFrame(
        {"modelo": "m", "origem": 1, "codigo": "a", "h": [1, 2], "escala": 10.0,
         "real": [20, 0], "previsto": [10, 10]}
    )  # fmt: skip
    assert erros_acumulados(d)["erro_acumulado"].tolist() == [1.0, 0.0]


PARAMETROS = {
    "previsao_semanal": np.array([100.0, 100, 100, 100]),
    "erros_acumulados": np.linspace(-1, 1, 101),
    "escala": 100.0,
    "nivel_servico": 0.9,
    "prazo_semanas": 2,
    "revisao_semanas": 1,
    "estoque_atual": 50,
}


def test_sugestao_de_estoque():
    s = sugerir(**PARAMETROS)
    assert s.demanda_prevista == 300
    assert s.estoque_seguranca == pytest.approx(80)
    assert s.comprar == 330


def test_sugestao_respeita_lote_pedido_em_aberto_e_ajuste():
    assert sugerir(**PARAMETROS, em_pedido=100, lote=24).comprar == 240  # 230 -> 10 caixas
    assert sugerir(**PARAMETROS | {"estoque_atual": 9999}).comprar == 0
    assert sugerir(**PARAMETROS, ajuste_demanda=0.1).estoque_alvo == pytest.approx(418)


@pytest.mark.parametrize(
    "troca", [{"prazo_semanas": 4}, {"nivel_servico": 1.0}, {"estoque_atual": -1}, {"lote": 0}]
)
def test_parametros_invalidos(troca):
    with pytest.raises(ValueError):
        sugerir(**PARAMETROS | troca)


def test_diferenca_de_wape_favorece_o_modelo_perfeito():
    base = {"origem": 1, "h": 1, "codigo": list("abcdef"), "real": [10, 20, 30, 40, 50, 60]}
    perfeito = pd.DataFrame(base | {"modelo": "x"}).assign(previsto=lambda d: d["real"])
    ruim = pd.DataFrame(base | {"modelo": "ref"}).assign(previsto=lambda d: d["real"] * 1.5)
    r = diferenca_wape(pd.concat([perfeito, ruim]), "x", "ref")
    assert r["diferenca"] == pytest.approx(-0.5)
    assert r["ic95_superior"] < 0


def test_escolha_descarta_modelo_que_subestima():
    geral = pd.DataFrame(
        {"modelo": ["a", "b", "c"], "wape": [0.5, 0.6, 0.7], "vies": [-0.2, 0.05, 0]}
    )
    assert escolher(geral) == "b"
    assert escolher(geral.assign(vies=0.5)) == "a"
