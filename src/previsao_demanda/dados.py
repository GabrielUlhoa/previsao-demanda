"""Download e leitura do Online Retail II."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config

COLUNAS = {
    "Invoice": "fatura",
    "StockCode": "codigo",
    "Description": "descricao",
    "Quantity": "quantidade",
    "InvoiceDate": "data",
    "Price": "preco",
    "Customer ID": "cliente",
    "Country": "pais",
}


def _sha256(caminho: Path) -> str:
    with caminho.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def baixar(destino: Path | None = None) -> Path:
    """Baixa o arquivo oficial e confere o hash. Não baixa de novo se já estiver íntegro."""
    destino = destino or config.DADOS / "raw" / "online_retail_ii.zip"
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_suffix(".parcial")
        urllib.request.urlretrieve(config.URL_DADOS, parcial)
        parcial.replace(destino)
    if _sha256(destino) != config.SHA256_DADOS:
        raise ValueError(
            f"Hash inesperado em {destino}. Apague o arquivo e baixe de novo; "
            "se persistir, a fonte mudou e os números do README não serão reproduzidos."
        )
    return destino


def carregar_bruto() -> pd.DataFrame:
    """Lê as duas abas da planilha (com cache em Parquet)."""
    cache = config.DADOS / "interim" / "bruto.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    with zipfile.ZipFile(baixar()) as z:
        conteudo = io.BytesIO(z.read("online_retail_II.xlsx"))
    abas = pd.read_excel(
        conteudo,
        sheet_name=None,
        engine="calamine",
        dtype={"Invoice": str, "StockCode": str, "Description": str},
    )
    bruto = pd.concat([d.assign(aba=i) for i, d in enumerate(abas.values())], ignore_index=True)
    bruto = bruto.rename(columns=COLUNAS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    bruto.to_parquet(cache)
    return bruto
