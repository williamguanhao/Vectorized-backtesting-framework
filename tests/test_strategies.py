"""Tests for bundled strategies."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.exceptions import StrategyError
from strategies.buy_and_hold import BuyAndHold
from strategies.mean_reversion import MeanReversionBollinger
from strategies.momentum import Momentum
from strategies.pair_trading import PairTradingZScore
from strategies.rsi_2 import RSI2
from strategies.sma_cross import SMACross
from strategies.spy_benchmark import SPYBenchmark
from strategies.trend_following_donchian import TrendFollowingDonchian
from strategies.trend_following_momentum import TrendFollowingMomentum
from strategies.turtle import Turtle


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


# ---------------------------------------------------------------------------
# PairTradingZScore
# ---------------------------------------------------------------------------


def _build_pair_prices(ratio: np.ndarray, base_b: float = 100.0) -> dict[str, pd.DataFrame]:
    """Build a 2-ticker price dict from a target A/B price ratio series."""
    n = len(ratio)
    dates = pd.bdate_range("2020-01-01", periods=n)
    b_close = np.full(n, base_b)
    a_close = ratio * b_close

    def _df(close: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "open": pd.Series(close).shift(1).fillna(close[0]),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000_000,
            },
            index=dates,
        )

    return {"A": _df(a_close), "B": _df(b_close)}


def _divergent_ratio(n: int = 500) -> np.ndarray:
    """A/B ratio: stable at 1.0 with micro noise, jumps +0.5 in the middle, reverts.

    Series is long enough that the rolling lookback near the end is fully past the
    spike window, so post-reversion bars are statistically quiet.
    """
    ratio = np.ones(n)
    rng = np.random.default_rng(42)
    ratio += rng.normal(0, 0.01, n)  # micro noise so std > 0 but z is well-behaved
    ratio[100:200] += 0.5  # divergence window
    return ratio


def test_pair_trading_same_ticker_raises() -> None:
    prices = _uptrend_then_downtrend()
    with pytest.raises(StrategyError):
        PairTradingZScore(ticker_a="X", ticker_b="X").generate_signals(prices)


def test_pair_trading_missing_ticker_raises() -> None:
    prices = _uptrend_then_downtrend()  # contains only "X"
    with pytest.raises(StrategyError):
        PairTradingZScore(ticker_a="A", ticker_b="B").generate_signals(prices)


def test_pair_trading_signals_valid() -> None:
    prices = _build_pair_prices(_divergent_ratio())
    sigs = PairTradingZScore("A", "B").generate_signals(prices)
    for sig in sigs.values():
        assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_pair_trading_non_pair_tickers_zero() -> None:
    prices = _build_pair_prices(_divergent_ratio())
    prices["C"] = prices["A"].copy()
    sigs = PairTradingZScore("A", "B").generate_signals(prices)
    assert (sigs["C"] == 0).all()


def test_pair_trading_divergent_ratio_emits_paired_signals() -> None:
    """Diverging ratio must produce matching long/short signals on both legs."""
    prices = _build_pair_prices(_divergent_ratio())
    sigs = PairTradingZScore("A", "B", lookback=60).generate_signals(prices)
    # At some point both legs are non-zero.
    nonzero = (sigs["A"] != 0) & (sigs["B"] != 0)
    assert nonzero.any()
    # Whenever both are non-zero, their signs must be opposite (paired trade).
    a_nz = sigs["A"][nonzero]
    b_nz = sigs["B"][nonzero]
    assert (a_nz == -b_nz).all()
    # After full reversion well past the spike window, signals mostly settle flat.
    # (Occasional noise-driven entries are expected and acceptable.)
    tail = sigs["A"].iloc[-80:]
    assert (tail == 0).mean() >= 0.85
    tail_b = sigs["B"].iloc[-80:]
    assert (tail_b == 0).mean() >= 0.85


def test_pair_trading_constant_ratio_no_signals() -> None:
    """Degenerate constant ratio (std=0) produces no entries."""
    n = 200
    prices = _build_pair_prices(np.full(n, 0.5))  # ratio is constant
    sigs = PairTradingZScore("A", "B").generate_signals(prices)
    assert (sigs["A"] == 0).all()
    assert (sigs["B"] == 0).all()


def test_pair_trading_defaults_pick_first_two_tickers() -> None:
    """Default args: strategy picks the first two tickers in the prices dict (CLI convention)."""
    prices = _build_pair_prices(_divergent_ratio())
    renamed = {"XOM": prices["A"], "CVX": prices["B"]}
    sigs = PairTradingZScore().generate_signals(renamed)
    # The pair must trade: at least one bar should be non-zero on each leg.
    assert (sigs["XOM"] != 0).any()
    assert (sigs["CVX"] != 0).any()
    # And they should be opposite-signed whenever both fire.
    nonzero = (sigs["XOM"] != 0) & (sigs["CVX"] != 0)
    assert (sigs["XOM"][nonzero] == -sigs["CVX"][nonzero]).all()


def test_pair_trading_defaults_insufficient_tickers_raises() -> None:
    """Default args with fewer than 2 tickers in the prices dict raises StrategyError."""
    prices = {"XOM": _build_pair_prices(_divergent_ratio())["A"]}
    with pytest.raises(StrategyError):
        PairTradingZScore().generate_signals(prices)


# ---------------------------------------------------------------------------
# TrendFollowingDonchian
# ---------------------------------------------------------------------------


def _single_ticker(close: np.ndarray) -> dict[str, pd.DataFrame]:
    n = len(close)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return {
        "X": pd.DataFrame(
            {
                "open": pd.Series(close).shift(1).fillna(close[0]),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000_000,
            },
            index=dates,
        )
    }


def test_donchian_long_only_breakout_persists() -> None:
    """After N-bar high breakout, signal stays at +1 through continued uptrend."""
    # 30 bars flat at 100; then a clean breakout above the prior 100*1.01 = 101 high.
    close = np.concatenate([np.full(30, 100.0), np.linspace(102.0, 115.0, 30)])
    sig = TrendFollowingDonchian(lookback=30, long_only=True).generate_signals(
        _single_ticker(close)
    )["X"]
    assert (sig.iloc[:30] == 0).all()
    assert (sig.iloc[31:] == 1).all()


def test_donchian_long_only_never_short() -> None:
    """In long_only mode signals are a subset of {0, +1} across any price path."""
    close = np.concatenate(
        [np.full(30, 100.0), np.linspace(102.0, 130.0, 20), np.linspace(130.0, 70.0, 30)]
    )
    sig = TrendFollowingDonchian(lookback=30, long_only=True).generate_signals(
        _single_ticker(close)
    )["X"]
    assert (sig != -1).all()


def test_donchian_long_short_emits_short_on_downtrend() -> None:
    """Sustained downtrend with long_only=False produces -1 signals."""
    # 30 bars flat at 100; then close drops below the prior 100*0.99 = 99 low.
    close = np.concatenate([np.full(30, 100.0), np.linspace(98.0, 80.0, 50)])
    sig = TrendFollowingDonchian(lookback=30, long_only=False).generate_signals(
        _single_ticker(close)
    )["X"]
    # After the downtrend is well established (60+), state is short.
    assert (sig.iloc[60:] == -1).all()


def test_donchian_signals_valid() -> None:
    """All Donchian outputs are in the valid {-1, 0, +1} contract."""
    sig = TrendFollowingDonchian(lookback=30).generate_signals(
        _uptrend_then_downtrend()
    )["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


# ---------------------------------------------------------------------------
# TrendFollowingMomentum
# ---------------------------------------------------------------------------


def test_momentum_flips_on_return_sign() -> None:
    """Mid-uptrend → +1; well into downtrend → -1."""
    close = np.concatenate([np.linspace(100.0, 130.0, 50), np.linspace(130.0, 95.0, 50)])
    sig = TrendFollowingMomentum(
        lookback=20, skip=0, long_only=False
    ).generate_signals(_single_ticker(close))["X"]
    assert (sig.iloc[40:55] == 1).all()
    assert (sig.iloc[85:95] == -1).all()


def test_momentum_long_only_no_short() -> None:
    """In long_only mode no -1 signals, even during sustained downtrends."""
    close = np.concatenate([np.linspace(100.0, 130.0, 50), np.linspace(130.0, 70.0, 50)])
    sig = TrendFollowingMomentum(
        lookback=20, skip=0, long_only=True
    ).generate_signals(_single_ticker(close))["X"]
    assert (sig != -1).all()
    assert (sig == 1).any()  # but does go long during the uptrend


# ---------------------------------------------------------------------------
# Turtle
# ---------------------------------------------------------------------------


def test_turtle_s1_default_fires_long_breakout() -> None:
    """Turtle S1 default (entry=20, exit=10) enters on 20-bar high breakout, holds."""
    close = np.concatenate(
        [np.full(25, 100.0), np.linspace(105.0, 130.0, 30)]
    )
    sig = Turtle(system="S1").generate_signals(_single_ticker(close))["X"]
    # After breakout (bar 26+) the position is held through the uptrend.
    assert (sig.iloc[26:] == 1).all()


def test_turtle_s2_uses_55_bar_entry() -> None:
    """Data that breaks the 20-bar high but never the 55-bar high: S1 fires, S2 stays flat."""
    # 25 bars flat at 100; then a 30-bar uptrend that tops at 115 — below the
    # 55-bar high watermark (~116.15), so S2's entry never clears.
    close = np.concatenate(
        [np.full(25, 100.0), np.linspace(105.0, 115.0, 30)]
    )
    sig_s1 = Turtle(system="S1").generate_signals(_single_ticker(close))["X"]
    sig_s2 = Turtle(system="S2").generate_signals(_single_ticker(close))["X"]
    assert (sig_s1 != 0).any()
    # S2 stays flat: 55-bar window requires at least 55 bars AND a breakout above
    # the prior max, neither of which this synthetic series provides.
    assert (sig_s2 == 0).all()


def test_turtle_s1_exit_on_quick_reversal() -> None:
    """After entry, the exit_lookback (10) drives an exit when close drops below the 10-bar low."""
    # 25 bars flat at 100, 10 bars up to 110 (triggers entry), 15 bars down to 90.
    close = np.concatenate(
        [
            np.full(25, 100.0),
            np.linspace(105.0, 110.0, 10),
            np.linspace(95.0, 90.0, 15),
        ]
    )
    sig = Turtle(system="S1").generate_signals(_single_ticker(close))["X"]
    # Entry fires during the uptrend.
    assert (sig == 1).any()
    # The deep reversal past the 10-bar low drives the exit; tail is flat.
    assert (sig.iloc[-5:] == 0).all()


def test_turtle_long_only_never_short() -> None:
    """In long_only mode signals are a subset of {0, +1} on any price path."""
    close = np.concatenate(
        [
            np.full(25, 100.0),
            np.linspace(105.0, 130.0, 10),
            np.linspace(130.0, 70.0, 15),
        ]
    )
    sig = Turtle(system="S1").generate_signals(_single_ticker(close))["X"]
    assert (sig != -1).all()


def test_turtle_signals_valid() -> None:
    """All Turtle outputs are in the valid {-1, 0, +1} contract."""
    sig = Turtle(system="S2").generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})
