"""Tests for portfolio sizing, rebalance cadence, and exposure caps."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio import PortfolioConfig, apply_rebalance_cadence, compute_weights


@pytest.fixture
def signals() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame(
        {
            "A": [1, 1, 1, 0, 0, -1, -1, -1, 1, 1],
            "B": [0, 0, 1, 1, 1, 0, 0, -1, -1, 0],
        },
        index=dates,
        dtype=int,
    )


@pytest.fixture
def prices() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=10)
    close = pd.Series(range(100, 110), index=dates, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000,
        },
        index=dates,
    )
    return {"A": df, "B": df}


def test_equal_weight_default(toy_prices: dict[str, pd.DataFrame]) -> None:
    dates = toy_prices["AAPL"].index
    sigs = pd.DataFrame({"AAPL": [1] * len(dates), "MSFT": [1] * len(dates)}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_gross_exposure=1.0, target_net_exposure=1.0)
    w = compute_weights(sigs, toy_prices, cfg)
    # Two longs, equal weight, gross = 1.0 -> each is 0.5
    assert w["AAPL"].iloc[0] == pytest.approx(0.5)
    assert w["MSFT"].iloc[0] == pytest.approx(0.5)


def test_short_signals_to_negative_weights(toy_prices: dict[str, pd.DataFrame]) -> None:
    dates = toy_prices["AAPL"].index
    sigs = pd.DataFrame({"AAPL": [-1] * len(dates), "MSFT": [1] * len(dates)}, index=dates, dtype=int)
    cfg = PortfolioConfig()
    w = compute_weights(sigs, toy_prices, cfg)
    # 1 long + 1 short; net 0, gross 1; each side gets 0.5
    assert w["AAPL"].iloc[0] == pytest.approx(-0.5)
    assert w["MSFT"].iloc[0] == pytest.approx(0.5)


def test_max_positions_filter() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B", "C", "D"]
    }
    sigs = pd.DataFrame(
        {"A": [1] * 5, "B": [1] * 5, "C": [1] * 5, "D": [1] * 5},
        index=dates, dtype=int,
    )
    cfg = PortfolioConfig(max_positions=2)
    w = compute_weights(sigs, prices, cfg)
    nonzero = (w != 0).sum(axis=1)
    assert (nonzero == 2).all()


def test_gross_exposure_cap() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B"]
    }
    sigs = pd.DataFrame({"A": [1] * 5, "B": [1] * 5}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_gross_exposure=0.5, target_net_exposure=0.5)
    w = compute_weights(sigs, prices, cfg)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(0.5)


def test_vol_target_inverse_vol_weighting() -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    rng = np.random.default_rng(42)
    prices = {}
    # Ticker A: high vol (sigma=5%); Ticker B: low vol (sigma=1%).
    for t, sigma in [("A", 0.05), ("B", 0.01)]:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, sigma, 30)))
        s = pd.Series(close, index=dates)
        prices[t] = pd.DataFrame(
            {"open": s, "high": s * 1.01, "low": s * 0.99, "close": s, "volume": 1_000_000},
            index=dates,
        )
    sigs = pd.DataFrame({"A": [1] * 30, "B": [1] * 30}, index=dates, dtype=int)
    cfg = PortfolioConfig(position_sizing="vol_target")
    w = compute_weights(sigs, prices, cfg)
    # A has higher vol -> lower weight; B has lower vol -> higher weight.
    valid = w.iloc[20:]  # after warm-up
    assert valid["A"].abs().mean() < valid["B"].abs().mean()


def test_fixed_fractional_caps_position() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B"]
    }
    sigs = pd.DataFrame({"A": [1] * 5, "B": [1] * 5}, index=dates, dtype=int)
    cfg = PortfolioConfig(position_sizing="fixed_fractional", fixed_fraction=0.10)
    w = compute_weights(sigs, prices, cfg)
    assert (w.abs() <= 0.10 + 1e-9).all().all()


def test_rebalance_on_signal_holds_through() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.5, 0.5, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "on_signal")
    # On day 0, only A is held; on day 1, A still held (same signal as day 0
    # for A); on day 2, signal flips for A and B → rebalance.
    assert out["A"].iloc[1] == pytest.approx(0.5)
    assert out["A"].iloc[2] == pytest.approx(0.0)
    assert out["B"].iloc[2] == pytest.approx(0.5)


def test_rebalance_daily() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.5, 0.5, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "daily")
    # All target weights carried forward as-is.
    pd.testing.assert_frame_equal(out, w)


def test_rebalance_weekly() -> None:
    # 2020-01-01 (Wed) starts ISO week 2020-W01; 2020-01-06 (Mon) starts W02.
    dates = pd.bdate_range("2020-01-01", periods=10)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5],
         "B": [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "weekly")
    # First week (idx 0-2): target = day 0's weight.
    assert out["A"].iloc[0] == pytest.approx(0.5)
    assert out["A"].iloc[2] == pytest.approx(0.5)
    # Second week (idx 3-7): target = last weight of week 1 (idx 2) = 0.0 for A.
    assert out["A"].iloc[3] == pytest.approx(0.0)
    assert out["A"].iloc[7] == pytest.approx(0.0)
    assert out["B"].iloc[3] == pytest.approx(0.5)
    # Third week (idx 8-9): target = last weight of week 2 (idx 7) = -0.5 for A.
    assert out["A"].iloc[8] == pytest.approx(-0.5)
    assert out["B"].iloc[8] == pytest.approx(0.0)