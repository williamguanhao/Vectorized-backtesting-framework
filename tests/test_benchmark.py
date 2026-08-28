"""Tests for benchmark loading and alignment."""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from backtester.benchmark import align_benchmark, get_benchmark_prices


def test_get_benchmark_prices_calls_data_load() -> None:
    fake = {"SPY": pd.DataFrame({"close": [400.0]}, index=pd.DatetimeIndex(["2020-01-01"]))}
    with patch("backtester.benchmark.load", return_value=fake) as mock_load:
        out = get_benchmark_prices("2020-01-01", "2020-12-31")
    mock_load.assert_called_once()
    assert "close" in out.columns


def test_align_benchmark_normalizes_to_initial_capital() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    bench = pd.DataFrame({"close": [100.0, 110.0, 121.0, 133.1, 146.41]}, index=dates)
    result_equity = pd.Series([100_000.0] * 5, index=dates)
    # Build a fake BacktestResult-like object with just .equity.
    class Fake:
        pass

    fake = Fake()
    fake.equity = result_equity
    out = align_benchmark(fake, bench, 100_000.0)
    # Day 0: 100k; day 4: 100k * (146.41 / 100) = 146_410.
    assert out.iloc[0] == pytest.approx(100_000.0)
    assert out.iloc[-1] == pytest.approx(146_410.0)