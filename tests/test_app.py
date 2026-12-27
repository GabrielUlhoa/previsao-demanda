"""Roda o app de verdade (sem navegador) sobre os arquivos versionados em sample_data/."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app" / "app.py")


@pytest.fixture
def app():
    a = AppTest.from_file(APP, default_timeout=60).run()
    assert not a.exception
    return a


def _compra(a) -> int:
    return int(a.metric[0].value.removesuffix(" un.").replace(".", ""))


def test_premissas_mudam_a_sugestao(app):
    inicial = _compra(app)
    assert inicial > 0
    app.number_input[0].set_value(10).run()
    assert _compra(app) == inicial - 10
    app.slider[2].set_value(99).run()
    assert _compra(app) > inicial - 10
    app.number_input[0].set_value(10_000_000).run()
    assert _compra(app) == 0


def test_todos_os_extremos_de_prazo_funcionam(app):
    for prazo in (3, 1):
        app.slider[0].set_value(prazo).run()
        assert not app.exception
        app.slider[1].set_value(4 - prazo).run()
        assert not app.exception


def test_troca_de_produto_e_avaliacao(app):
    assert "Natal" in app.warning[0].value
    app.selectbox[0].select_index(len(app.selectbox[0].options) - 1).run()
    app.toggle[0].set_value(True).run()
    assert not app.exception


def test_mudar_o_prazo_preserva_o_intervalo_entre_compras(app):
    app.slider[0].set_value(1).run()
    app.slider[1].set_value(2).run()
    app.slider[0].set_value(2).run()
    assert app.slider[1].value == 2
    app.slider[0].set_value(3).run()
    assert app.slider[1].value == 1
