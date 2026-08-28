"""Benchmark loading and alignment for SPY (or any ticker)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from backtester.data import load

if TYPE_CHECKING:
    from backtester.engine import BacktestResult


def get_benchmark_prices(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    ticker: str = "SPY",
    cache_dir: str = "./data",
) -> pd.DataFrame:
    """Download (cached) benchmark prices; return a DataFrame with 'close' column."""
    data = load([ticker], start, end, cache_dir=cache_dir)
    return data[ticker]


def align_benchmark(
    result: "BacktestResult", benchmark_df: pd.DataFrame, initial_capital: float
) -> pd.Series:
    """Normalize buy-and-hold benchmark to the result's period and starting capital."""
    bench = benchmark_df["close"].reindex(result.equity.index).ffill()
    if bench.iloc[0] == 0 or pd.isna(bench.iloc[0]):
        return pd.Series(initial_capital, index=result.equity.index)
    normalized = bench / bench.iloc[0] * initial_capital
    normalized.name = "benchmark"
    return normalized