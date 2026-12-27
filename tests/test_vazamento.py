"""O passado não pode mudar quando o futuro muda."""

import numpy as np
import pandas as pd
import pytest

from previsao_demanda import config, validacao
from previsao_demanda.features import (
    calendario,
    conjunto_treino,
    escala,
    features_na_origem,
    selecionar_produtos,
)
from previsao_demanda.intervalos import aplicar
from previsao_demanda.modelos import MODELOS, prever

ORIGEM = 60


@pytest.fixture
def futuro_alterado(painel):
    outro = painel.copy()
    outro.iloc[ORIGEM + 1 :] = 999_999
    return outro


def test_features_selecao_e_escala_ignoram_o_futuro(painel, futuro_alterado):
    produtos = selecionar_produtos(painel, ORIGEM, 8)
    assert produtos == selecionar_produtos(futuro_alterado, ORIGEM, 8)
    np.testing.assert_array_equal(
        escala(painel, ORIGEM, produtos), escala(futuro_alterado, ORIGEM, produtos)
    )
    pd.testing.assert_frame_equal(
        features_na_origem(painel, ORIGEM, produtos),
        features_na_origem(futuro_alterado, ORIGEM, produtos),
    )


def test_features_nao_mudam_se_o_futuro_nem_existir(painel):
    produtos = selecionar_produtos(painel, ORIGEM, 8)
    pd.testing.assert_frame_equal(
        features_na_origem(painel, ORIGEM, produtos),
        features_na_origem(painel.iloc[: ORIGEM + 1], ORIGEM, produtos),
    )


def test_teste_de_vazamento_detecta_feature_que_olha_o_presente(painel):
    """Controle: mudar a própria origem precisa mudar as features."""
    outro = painel.copy()
    outro.iloc[ORIGEM] = 999_999
    produtos = list(painel.columns)
    a = features_na_origem(painel, ORIGEM, produtos)
    assert not a.equals(features_na_origem(outro, ORIGEM, produtos))


def test_treino_so_tem_alvos_ja_observados(painel, futuro_alterado):
    treino = conjunto_treino(painel, ORIGEM, 30, 8)
    alvo = treino["origem"] + treino["h"]
    assert alvo.max() == ORIGEM
    assert alvo.min() > ORIGEM - 30
    pd.testing.assert_frame_equal(treino, conjunto_treino(futuro_alterado, ORIGEM, 30, 8))


def test_alvo_de_treino_corresponde_a_semana_prevista(painel):
    linha = conjunto_treino(painel, ORIGEM, 30, 8).sample(1, random_state=1).iloc[0]
    real = painel[linha["codigo"]].iloc[int(linha["origem"] + linha["h"])]
    assert linha["alvo"] * linha["escala"] == pytest.approx(real)


@pytest.mark.parametrize("nome", list(MODELOS))
def test_modelos_ignoram_o_futuro(nome, painel, futuro_alterado, monkeypatch):
    monkeypatch.setitem(config.LGBM, "n_estimators", 10)
    produtos = list(painel.columns[:4])
    a = prever(MODELOS[nome], painel, ORIGEM, produtos)
    b = prever(MODELOS[nome], futuro_alterado, ORIGEM, produtos)
    assert a.shape == (config.HORIZONTE, 4)
    assert (a >= 0).all()
    np.testing.assert_array_equal(a, b)


def test_calendario_nao_depende_de_vendas():
    c = calendario(pd.Timestamp("2010-12-27"))
    assert (c["fechada"], c["feriados"]) == (1, 2)
    assert calendario(pd.Timestamp("2010-12-20"))["semanas_ate_natal"] == 0


def test_validacao_termina_antes_do_teste():
    n = 104
    val, teste = validacao.origens(n, "validacao"), validacao.origens(n, "teste")
    primeiro_teste = n - config.SEMANAS_TESTE
    assert max(val) + config.HORIZONTE < primeiro_teste
    assert min(teste) + 1 == primeiro_teste
    previstas = [o + h for o in teste for h in range(1, config.HORIZONTE + 1)]
    assert previstas == list(range(primeiro_teste, n))


def test_intervalo_usa_apenas_janelas_ja_concluidas():
    rng = np.random.default_rng(0)
    blocos = [
        pd.DataFrame(
            {"modelo": "m", "origem": o, "h": 1, "codigo": range(50), "escala": 1.0,
             "previsto": 10.0, "real": 10 + rng.normal(size=50)}
        )
        for o in (50, 54, 58)
    ]  # fmt: skip
    d = pd.concat(blocos, ignore_index=True)
    outro = d.copy()
    outro.loc[outro["origem"] == 58, "real"] = 1e6
    a, b = aplicar(d), aplicar(outro)
    assert a.loc[a["origem"] == 50, "inferior"].isna().all()
    pd.testing.assert_frame_equal(a[["inferior", "superior"]], b[["inferior", "superior"]])
