"""Linha de comando: preparar -> validar -> teste-final -> prever -> figuras."""

from __future__ import annotations

import argparse
import json
from datetime import date

import pandas as pd

from . import config, dados, figuras, limpeza, validacao
from .estoque import atendimento_historico
from .features import escala, selecionar_produtos, semana_fechada
from .intervalos import aplicar, cobertura, erros_acumulados
from .metricas import diferenca_wape, tabela
from .modelos import MODELOS, NOMES, REFERENCIAS, prever

PROCESSADOS = config.DADOS / "processed"
REGISTRO = config.RELATORIOS / "teste_registro.json"
ESCOLHA = config.RELATORIOS / "escolha.json"


def _salvar_json(caminho, conteudo) -> None:
    texto = json.dumps(conteudo, indent=2, ensure_ascii=False)
    caminho.write_text(texto + "\n", encoding="utf-8")


def _ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def _painel() -> pd.DataFrame:
    caminho = PROCESSADOS / "painel.parquet"
    if not caminho.exists():
        raise SystemExit("Painel não encontrado. Rode antes: previsao-demanda preparar")
    return pd.read_parquet(caminho)


def preparar() -> None:
    bruto = dados.carregar_bruto()
    vendas, regras = limpeza.limpar(bruto)
    painel = limpeza.montar_painel(vendas, bruto["data"].min(), bruto["data"].max())
    PROCESSADOS.mkdir(parents=True, exist_ok=True)
    config.RELATORIOS.mkdir(exist_ok=True)
    painel.to_parquet(PROCESSADOS / "painel.parquet")
    limpeza.descricoes(vendas).to_frame().to_parquet(PROCESSADOS / "descricoes.parquet")
    regras.to_csv(config.RELATORIOS / "limpeza.csv", index=False)
    print(regras.to_string(index=False))
    print(f"\nPainel: {painel.shape[0]} semanas x {painel.shape[1]} produtos")


def _registrar_mlflow(etapa: str, previsoes: pd.DataFrame) -> None:
    import mlflow

    config.DADOS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{config.DADOS / 'mlflow.db'}")
    nome = "previsao-demanda"
    if mlflow.get_experiment_by_name(nome) is None:
        mlflow.create_experiment(
            nome, artifact_location=(config.DADOS / "mlartifacts").resolve().as_uri()
        )
    mlflow.set_experiment(nome)
    geral = tabela(previsoes, ["modelo"]).set_index("modelo")
    cob = cobertura(previsoes, ["modelo"]).set_index("modelo")
    for modelo in geral.index:
        with mlflow.start_run(run_name=f"{etapa}-{modelo}"):
            mlflow.set_tags({"etapa": etapa, "modelo": modelo})
            mlflow.log_params(
                {
                    "config": config.hash_config(),
                    "horizonte": config.HORIZONTE,
                    "n_produtos": config.N_PRODUTOS,
                }
            )
            if modelo == "lightgbm":
                mlflow.log_params(config.LGBM | {"objetivo": config.LGBM_OBJETIVO})
            if modelo == "lightgbm_mediana":
                mlflow.log_params(config.LGBM | config.LGBM_MEDIANA)
            if modelo == "media_movel":
                mlflow.log_param("janela", config.MEDIA_MOVEL)
            mlflow.log_metrics(geral.loc[modelo, ["wape", "mae", "vies"]].astype(float).to_dict())
            if modelo in cob.index:
                mlflow.log_metric("cobertura", float(cob.loc[modelo, "cobertura"]))
            for i, linha in enumerate(
                tabela(previsoes[previsoes["modelo"] == modelo], ["origem"]).itertuples()
            ):
                mlflow.log_metric("wape_janela", linha.wape, step=i)


def _relatorios(etapa: str, previsoes: pd.DataFrame) -> pd.DataFrame:
    geral = tabela(previsoes, ["modelo"]).merge(
        cobertura(previsoes, ["modelo"]), on="modelo", how="left"
    )
    geral = geral.sort_values("wape")
    destinos = {
        f"{etapa}_geral": geral,
        f"{etapa}_produto": tabela(previsoes, ["codigo", "modelo"]),
        f"{etapa}_janela": tabela(previsoes, ["origem", "modelo"]),
        f"{etapa}_horizonte": tabela(previsoes, ["h", "modelo"]).merge(
            cobertura(previsoes, ["h", "modelo"]), on=["h", "modelo"], how="left"
        ),
    }
    for nome, d in destinos.items():
        d.to_csv(config.RELATORIOS / f"{nome}.csv", index=False, float_format="%.5f")
    print(geral.round(3).to_string(index=False))
    return geral


def escolher(geral: pd.DataFrame) -> str:
    """Menor WAPE entre os modelos com viés aceitável (ou entre todos, se nenhum passar)."""
    aceitos = geral[geral["vies"].abs() <= config.VIES_MAXIMO]
    return (aceitos if len(aceitos) else geral).sort_values("wape").iloc[0]["modelo"]


def validar() -> None:
    painel = _painel()
    lista = validacao.origens(len(painel), "validacao")
    # O período de teste é cortado aqui: a validação nem chega a recebê-lo.
    previsoes = aplicar(validacao.avaliar(painel.iloc[: len(painel) - config.SEMANAS_TESTE], lista))
    previsoes.to_parquet(PROCESSADOS / "validacao.parquet")
    geral = _relatorios("validacao", previsoes)
    referencia = geral[geral["modelo"].isin(REFERENCIAS)].iloc[0]["modelo"]
    escolhido = escolher(geral)
    _salvar_json(
        ESCOLHA,
        {
            "config": config.hash_config(),
            "modelo_app": escolhido,
            "referencia": referencia,
            "comparacao": {
                m: diferenca_wape(previsoes, m, referencia) for m in MODELOS if m not in REFERENCIAS
            },
        },
    )
    _registrar_mlflow("validacao", previsoes)
    print(f"\nModelo escolhido para o app: {NOMES[escolhido]}")


def teste_final() -> None:
    """Avalia o teste. A primeira execução trava a configuração usada.

    Repetir com a mesma configuração só reproduz os números. Com outra configuração, recusa:
    ajustar o modelo olhando o teste invalidaria o resultado.
    """
    if not ESCOLHA.exists() or _ler_json(ESCOLHA)["config"] != config.hash_config():
        raise SystemExit("A validação não corresponde à configuração atual. Rode: validar")
    if REGISTRO.exists() and _ler_json(REGISTRO)["config"] != config.hash_config():
        raise SystemExit(
            "O período de teste já foi usado com outra configuração. "
            "Para uma nova avaliação honesta é preciso um novo período de dados."
        )
    caminho = PROCESSADOS / "validacao.parquet"
    if not caminho.exists():
        raise SystemExit("Previsões da validação não encontradas. Rode antes: validar")
    painel = _painel()
    escolha = _ler_json(ESCOLHA)
    # Trava antes de avaliar: se algo falhar no meio, o teste já conta como usado.
    if not REGISTRO.exists():
        _salvar_json(
            REGISTRO,
            {"config": config.hash_config(), "primeira_execucao": date.today().isoformat()},
        )
    teste = validacao.avaliar(painel, validacao.origens(len(painel), "teste"))
    anteriores = pd.read_parquet(caminho)
    todas = pd.concat([anteriores.drop(columns=["inferior", "superior"]), teste])
    todas = aplicar(todas.reset_index(drop=True))
    teste = todas[todas["origem"].isin(teste["origem"].unique())]
    todas.to_parquet(PROCESSADOS / "previsoes_avaliadas.parquet")
    _relatorios("teste", teste)
    comparacoes = {
        m: diferenca_wape(teste, m, escolha["referencia"]) for m in MODELOS if m not in REFERENCIAS
    }
    _salvar_json(config.RELATORIOS / "teste_comparacao.json", comparacoes)
    _registrar_mlflow("teste", teste)


def prever_futuro() -> None:
    """Prevê as 4 semanas após o fim dos dados e exporta os arquivos pequenos usados pelo app."""
    painel = _painel()
    modelo = _ler_json(ESCOLHA)["modelo_app"]
    caminho = PROCESSADOS / "previsoes_avaliadas.parquet"
    if not caminho.exists():
        raise SystemExit("Rode antes: previsao-demanda teste-final")
    avaliadas = pd.read_parquet(caminho)
    avaliadas = avaliadas[avaliadas["modelo"] == modelo]
    origem = len(painel) - 1
    produtos = selecionar_produtos(painel, origem, config.N_PRODUTOS)
    previsto = prever(MODELOS[modelo], painel, origem, produtos)
    futuro = pd.concat(
        pd.DataFrame(
            {
                "modelo": modelo,
                "origem": origem,
                "h": h,
                "semana": painel.index[-1] + pd.Timedelta(weeks=h),
                "codigo": produtos,
                "previsto": previsto[h - 1],
                "escala": escala(painel, origem, produtos),
            }
        )
        for h in range(1, config.HORIZONTE + 1)
    )
    colunas = ["modelo", "origem", "h", "semana", "codigo", "real", "previsto", "escala"]
    juntas = pd.concat([avaliadas[colunas], futuro], ignore_index=True)
    futuro = aplicar(juntas).query("origem == @origem").drop(columns=["real", "origem"])
    fechadas = futuro["semana"].map(semana_fechada)
    futuro.loc[fechadas, ["inferior", "superior"]] = 0.0

    destino = config.AMOSTRA
    destino.mkdir(exist_ok=True)
    nomes = pd.read_parquet(PROCESSADOS / "descricoes.parquet")["descricao"]
    pd.DataFrame({"codigo": produtos, "descricao": nomes.reindex(produtos).to_numpy()}).to_csv(
        destino / "produtos.csv", index=False
    )
    painel[produtos].to_csv(destino / "historico.csv")
    futuro.to_csv(destino / "previsao.csv", index=False, float_format="%.3f")
    colunas = ["semana", "codigo", "h", "real", "previsto", "inferior", "superior"]
    avaliadas[colunas].to_csv(destino / "avaliacao.csv", index=False, float_format="%.3f")
    erros_acumulados(avaliadas)[["h", "erro_acumulado"]].round(5).to_csv(
        destino / "erros_acumulados.csv", index=False
    )
    atendimento = pd.concat(atendimento_historico(avaliadas, n) for n in (0.8, 0.9, 0.95))
    atendimento.to_csv(
        config.RELATORIOS / "estoque_atendimento.csv", index=False, float_format="%.4f"
    )
    print(f"Previsão de {len(produtos)} produtos com {NOMES[modelo]} salva em {destino}")


def main() -> None:
    comandos = {
        "preparar": preparar,
        "validar": validar,
        "teste-final": teste_final,
        "prever": prever_futuro,
        "figuras": figuras.gerar,
    }
    parser = argparse.ArgumentParser(prog="previsao-demanda", description=__doc__)
    parser.add_argument("comando", choices=[*comandos, "tudo"])
    comando = parser.parse_args().comando
    for nome in comandos if comando == "tudo" else [comando]:
        print(f"\n== {nome} ==")
        comandos[nome]()


if __name__ == "__main__":
    main()
