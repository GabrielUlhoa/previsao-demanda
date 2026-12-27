import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def painel() -> pd.DataFrame:
    """Painel sintético: 80 semanas, 12 produtos com níveis e zeros diferentes."""
    rng = np.random.default_rng(0)
    semanas = pd.date_range("2009-12-07", periods=80, freq="7D", name="semana")
    niveis = np.linspace(20, 300, 12)
    dados = rng.poisson(niveis, size=(80, 12)) * (rng.random((80, 12)) > 0.1)
    return pd.DataFrame(dados, index=semanas, columns=[f"{10000 + i}" for i in range(12)])
