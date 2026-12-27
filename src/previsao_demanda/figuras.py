"""Figuras do README, geradas a partir dos relatórios em ``reports/``."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .modelos import NOMES

DESTAQUE, NEUTRO, REFERENCIA, TEXTO = "#2a78d6", "#b9bdc4", "#eb6834", "#444444"
ESTILO = {
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cccccc",
    "text.color": TEXTO,
    "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO,
    "ytick.color": TEXTO,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
}


def _ler(nome: str) -> pd.DataFrame:
    return pd.read_csv(config.RELATORIOS / f"{nome}.csv", dtype={"codigo": str})


def wape_por_modelo(escolhido: str):
    val = _ler("validacao_geral").set_index("modelo")
    teste = _ler("teste_geral").set_index("modelo")
    ordem = val.sort_values("wape", ascending=False).index
    fig, eixos = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True, sharex=True)
    for ax, dados, titulo in zip(
        eixos, (val, teste), ("Validação (8 janelas)", "Teste final (3 janelas)"), strict=True
    ):
        valores = dados.loc[ordem, "wape"] * 100
        cores = [DESTAQUE if m == escolhido else NEUTRO for m in ordem]
        ax.barh([NOMES[m] for m in ordem], valores, color=cores, height=0.6)
        for i, (modelo, v) in enumerate(valores.items()):
            vies = dados.loc[modelo, "vies"] * 100
            ax.text(v + 1, i, f"{v:.1f}%  (viés {vies:+.0f}%)".replace(".", ","), va="center")
        ax.set_title(titulo, loc="left")
        ax.set_xlim(0, max(val["wape"].max(), teste["wape"].max()) * 100 * 1.45)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(
        "Erro WAPE por modelo (menor é melhor); em azul, o usado no app", x=0.01, ha="left"
    )
    fig.tight_layout()
    return fig


def por_produto(escolhido: str, referencia: str):
    d = _ler("teste_produto")
    w = d.pivot_table(index="codigo", columns="modelo", values="wape")
    dif = ((w[escolhido] - w[referencia]) * 100).dropna().sort_values()
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    cores = [DESTAQUE if v < 0 else REFERENCIA for v in dif]
    ax.bar(range(len(dif)), dif, color=cores, width=0.75)
    ax.axhline(0, color="#888888", lw=1)
    vence = int((dif < 0).sum())
    ax.set_title(
        f"{NOMES[escolhido]} erra menos em {vence} dos {len(dif)} produtos do teste", loc="left"
    )
    ax.set_ylabel(f"Diferença de WAPE (p.p.)\ncontra {NOMES[referencia].lower()}")
    ax.set_xlabel("Produtos, do maior ganho à maior perda (azul: modelo melhor; laranja: pior)")
    ax.set_xticks([])
    fig.tight_layout()
    return fig


def gerar() -> None:
    escolha = json.loads((config.RELATORIOS / "escolha.json").read_text(encoding="utf-8"))
    destino = config.RELATORIOS / "figuras"
    destino.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(ESTILO):
        wape_por_modelo(escolha["modelo_app"]).savefig(destino / "wape_por_modelo.png")
        por_produto(escolha["modelo_app"], escolha["referencia"]).savefig(
            destino / "ganho_por_produto.png"
        )
        plt.close("all")
    print(f"Figuras salvas em {destino}")
