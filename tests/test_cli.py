"""A trava do teste final é uma promessa do projeto: precisa falhar quando deve."""

import json

import pandas as pd
import pytest

from previsao_demanda import cli, config
from previsao_demanda.estoque import atendimento_historico


@pytest.fixture
def pasta(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ESCOLHA", tmp_path / "escolha.json")
    monkeypatch.setattr(cli, "REGISTRO", tmp_path / "registro.json")
    monkeypatch.setattr(cli, "PROCESSADOS", tmp_path)

    def avaliar(*args):
        raise RuntimeError("chegou ao teste")

    monkeypatch.setattr(cli.validacao, "avaliar", avaliar)
    return tmp_path


def _gravar(pasta, nome, hash_):
    conteudo = {"config": hash_, "modelo_app": "lightgbm", "referencia": "media_movel"}
    (pasta / nome).write_text(json.dumps(conteudo))


def test_recusa_validacao_de_outra_configuracao(pasta):
    _gravar(pasta, "escolha.json", "outra")
    with pytest.raises(SystemExit, match="Rode: validar"):
        cli.teste_final()


def test_recusa_reusar_o_teste_com_outra_configuracao(pasta, monkeypatch):
    _gravar(pasta, "registro.json", config.hash_config())
    monkeypatch.setattr(config, "MEDIA_MOVEL", 5)
    _gravar(pasta, "escolha.json", config.hash_config())
    with pytest.raises(SystemExit, match="já foi usado"):
        cli.teste_final()


def test_sem_previsoes_da_validacao_orienta_o_usuario(pasta):
    _gravar(pasta, "escolha.json", config.hash_config())
    with pytest.raises(SystemExit, match="validar"):
        cli.teste_final()


def test_trava_e_gravada_antes_de_avaliar(pasta, painel):
    _gravar(pasta, "escolha.json", config.hash_config())
    painel.to_parquet(pasta / "painel.parquet")
    pd.DataFrame().to_parquet(pasta / "validacao.parquet")
    with pytest.raises(RuntimeError, match="chegou ao teste"):
        cli.teste_final()
    assert json.loads((pasta / "registro.json").read_text())["config"] == config.hash_config()


def test_registro_versionado_corresponde_a_configuracao_atual():
    registro = json.loads((config.RELATORIOS / "teste_registro.json").read_text())
    assert registro["config"] == config.hash_config()


def test_atendimento_usa_so_janelas_concluidas():
    d = pd.DataFrame(
        {"modelo": "m", "h": 1, "codigo": "a", "escala": 1.0, "previsto": 10.0,
         "origem": [50, 54, 58], "real": [12, 11, 99]}
    )  # fmt: skip
    r = atendimento_historico(d, 0.9).set_index("origem")["atendimento"]
    assert r.to_dict() == {54: 1.0, 58: 0.0}
