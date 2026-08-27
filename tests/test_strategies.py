"""Tests for bundled strategies."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.buy_and_hold import BuyAndHold
from strategies.mean_reversion import MeanReversionBollinger
from strategies.momentum import Momentum
from strategies.rsi_2 import RSI2
from strategies.sma_cross import SMACross
from strategies.spy_benchmark import SPYBenchmark


def _uptrend_then_downtrend() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=200)
    n = len(dates)
    # Up for 100 days, down for 100 days.
    up = np.arange(100.0, 150.0, 0.5)
    down = np.arange(150.0, 50.0, -0.5)[:100]
    close = pd.Series(np.concatenate([up, down]), index=dates)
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
    return {"X": df}


def test_sma_cross_signals_have_valid_values() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})
    assert (sig != 0).any()


def test_sma_cross_long_in_uptrend() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    # After warm-up, uptrend should produce +1 for a sustained period.
    assert (sig.iloc[60:95] == 1).all()


def test_sma_cross_short_in_downtrend() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    # After the trend reverses, signals should flip to -1.
    assert (sig.iloc[150:180] == -1).all()


def test_momentum_signals_valid() -> None:
    sig = Momentum(60, 5, top_n=3).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_mean_reversion_signals_valid() -> None:
    sig = MeanReversionBollinger(20, 2.0).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_rsi2_signals_valid() -> None:
    sig = RSI2(2, 10, 90).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_buy_and_hold_is_always_long() -> None:
    sig = BuyAndHold().generate_signals(_uptrend_then_downtrend())["X"]
    assert (sig == 1).all()


def test_spy_benchmark_filters_other_tickers() -> None:
    prices = {
        "AAPL": _uptrend_then_downtrend()["X"],
        "MSFT": _uptrend_then_downtrend()["X"],
    }
    sigs = SPYBenchmark().generate_signals(prices)
    # SPYBenchmark returns 0 for non-SPY tickers.
    assert (sigs["AAPL"] == 0).all()
    assert (sigs["MSFT"] == 0).all()
