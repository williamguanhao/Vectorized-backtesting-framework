"""Shared pytest fixtures."""
from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def toy_prices() -> dict[str, pd.DataFrame]:
    """Two tickers, 100 trading days, deterministic synthetic prices."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    n = len(dates)
    base = pd.Series(range(1, n + 1), dtype=float, index=dates)
    aapl_close = 100.0 + base * 0.5      # monotonically up
    msft_close = 100.0 - base * 0.2      # monotonically down
    out = {}
    for ticker, close in [("AAPL", aapl_close), ("MSFT", msft_close)]:
        df = pd.DataFrame(
            {
                "open": close.shift(1).fillna(close.iloc[0]),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000_000,
            },
            index=dates,
        )
        out[ticker] = df
    return out


@pytest.fixture
def tmp_cache_dir(tmp_path) -> str:
    return str(tmp_path / "data")
