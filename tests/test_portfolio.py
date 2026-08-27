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


def _flat_prices(tickers: list[str], n: int = 5) -> dict[str, pd.DataFrame]:
    """Constant-price OHLCV frames for `tickers`, used by sizing/exposure tests."""
    dates = pd.bdate_range("2020-01-01", periods=n)
    return {
        t: pd.DataFrame(
            {"close": [100.0] * n, "open": [100.0] * n, "high": [101.0] * n,
             "low": [99.0] * n, "volume": [1_000_000] * n},
            index=dates,
        )
        for t in tickers
    }


@pytest.mark.parametrize(
    ("n_tickers", "fixed_fraction", "target_gross"),
    [
        (2, 0.10, 1.0),   # gross 0.20 < cap -> clamp is a no-op
        (20, 0.10, 1.0),  # gross 2.00 > cap -> clamp scales down to 1.0
        (1, 0.50, 0.1),   # single position larger than the whole gross budget
    ],
)
def test_fixed_fractional_respects_gross_cap(
    n_tickers: int, fixed_fraction: float, target_gross: float
) -> None:
    """fixed_fractional must never exceed the gross budget (no unbounded leverage)."""
    tickers = [f"T{i}" for i in range(n_tickers)]
    prices = _flat_prices(tickers)
    dates = prices[tickers[0]].index
    sigs = pd.DataFrame({t: [1] * len(dates) for t in tickers}, index=dates, dtype=int)
    cfg = PortfolioConfig(
        position_sizing="fixed_fractional",
        fixed_fraction=fixed_fraction,
        target_gross_exposure=target_gross,
    )
    w = compute_weights(sigs, prices, cfg)
    # Per-position weight never exceeds the fixed fraction...
    assert (w.abs() <= fixed_fraction + 1e-9).all().all()
    # ...and the whole book never exceeds the gross budget.
    assert (w.abs().sum(axis=1) <= target_gross + 1e-9).all()


def test_fixed_fractional_gross_clamp_scales_down_but_not_up() -> None:
    """The gross rule is a clamp: a book under budget is left alone, not levered up."""
    tickers = ["A", "B"]
    prices = _flat_prices(tickers)
    dates = prices["A"].index
    sigs = pd.DataFrame({t: [1] * len(dates) for t in tickers}, index=dates, dtype=int)
    cfg = PortfolioConfig(
        position_sizing="fixed_fractional", fixed_fraction=0.10, target_gross_exposure=1.0
    )
    w = compute_weights(sigs, prices, cfg)
    # gross is 0.20, well under the 1.0 budget -> weights untouched (NOT scaled to 0.5 each).
    assert w["A"].iloc[0] == pytest.approx(0.10)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(0.20)


def test_net_exposure_target_scales_long_book() -> None:
    """target_net_exposure sets the net of a long-only book."""
    tickers = ["A", "B", "C", "D"]
    prices = _flat_prices(tickers)
    dates = prices["A"].index
    sigs = pd.DataFrame({t: [1] * len(dates) for t in tickers}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_net_exposure=0.5, target_gross_exposure=1.0)
    w = compute_weights(sigs, prices, cfg)
    # 4 equal longs scaled so net == 0.5; gross (0.5) is under the 1.0 cap.
    assert w.sum(axis=1).iloc[0] == pytest.approx(0.5)
    assert w["A"].iloc[0] == pytest.approx(0.125)


def test_net_exposure_target_on_tilted_long_short_book() -> None:
    """A long-tilted long/short book is scaled so its net hits the target."""
    prices = _flat_prices(["A", "B", "C"])
    dates = prices["A"].index
    # 2 longs + 1 short -> raw net = +1, raw gross = 3.
    sigs = pd.DataFrame(
        {"A": [1] * len(dates), "B": [1] * len(dates), "C": [-1] * len(dates)},
        index=dates, dtype=int,
    )
    cfg = PortfolioConfig(target_net_exposure=0.5, target_gross_exposure=10.0)
    w = compute_weights(sigs, prices, cfg)
    # net scale = 0.5 / 1 = 0.5 -> weights (0.5, 0.5, -0.5); net 0.5, gross 1.5 < 10.
    assert w.sum(axis=1).iloc[0] == pytest.approx(0.5)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(1.5)


def test_net_exposure_preserves_sign_of_short_book() -> None:
    """An all-short book stays net-SHORT even against a positive target_net."""
    prices = _flat_prices(["A", "B"])
    dates = prices["A"].index
    sigs = pd.DataFrame({t: [-1] * len(dates) for t in ["A", "B"]}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_net_exposure=1.0, target_gross_exposure=1.0)
    w = compute_weights(sigs, prices, cfg)
    # |net| == 1.0 but the sign is preserved: net is -1.0, not +1.0.
    assert w.sum(axis=1).iloc[0] == pytest.approx(-1.0)
    assert (w.iloc[0] < 0).all()


def test_net_exposure_zero_net_book_left_untouched() -> None:
    """A balanced long/short book has net 0; no scalar can change that, so skip."""
    prices = _flat_prices(["A", "B"])
    dates = prices["A"].index
    sigs = pd.DataFrame(
        {"A": [1] * len(dates), "B": [-1] * len(dates)}, index=dates, dtype=int
    )
    cfg = PortfolioConfig(target_net_exposure=1.0, target_gross_exposure=1.0)
    w = compute_weights(sigs, prices, cfg)
    # Net stays 0 (not NaN/inf); gross is clamped to the 1.0 budget.
    assert w.sum(axis=1).iloc[0] == pytest.approx(0.0)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)


def test_gross_cap_is_a_clamp_not_a_normalization() -> None:
    """An under-budget book is never levered UP to meet target_gross."""
    prices = _flat_prices(["A", "B"])
    dates = prices["A"].index
    sigs = pd.DataFrame({t: [1] * len(dates) for t in ["A", "B"]}, index=dates, dtype=int)
    # net target 0.2 puts gross at 0.2, far below the 1.0 gross budget.
    cfg = PortfolioConfig(target_net_exposure=0.2, target_gross_exposure=1.0)
    w = compute_weights(sigs, prices, cfg)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(0.2)


def test_gross_cap_binds_when_net_scaling_overshoots() -> None:
    """When net scaling pushes gross past the budget, the gross clamp wins."""
    prices = _flat_prices(["A", "B", "C"])
    dates = prices["A"].index
    # 2 longs + 1 short: raw net = 1, raw gross = 3.
    sigs = pd.DataFrame(
        {"A": [1] * len(dates), "B": [1] * len(dates), "C": [-1] * len(dates)},
        index=dates, dtype=int,
    )
    cfg = PortfolioConfig(target_net_exposure=1.0, target_gross_exposure=1.0)
    w = compute_weights(sigs, prices, cfg)
    # Net scale = 1.0 -> gross 3.0, clamped by 1/3 -> gross exactly 1.0.
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(1.0)
    # Net is scaled down proportionally by the clamp; sign still long.
    assert w.sum(axis=1).iloc[0] == pytest.approx(1.0 / 3.0)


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