"""Tests for risk overlays: stop-loss, take-profit, trailing stop, max drawdown."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.risk import RiskConfig, apply_risk_overlay, update_entry_state


@pytest.fixture
def two_day_positions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Two-day mixed long/short portfolio.

    Returns (positions, entry_prices, trailing_highs, trailing_lows, closes, equity).
    Day 0: A +10% (close 55 vs entry 50), B short +10% (close 180 vs entry 200).
    Day 1: A -10% (close 45 vs entry 50), B short -10% (close 220 vs entry 200).
    """
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100], "B": [-50, -50]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 45.0, "B": 220.0})
    equity = pd.Series([100_000.0, 90_000.0], index=dates, dtype=float)
    return positions, entry_prices, trailing_highs, trailing_lows, closes, equity


def test_update_entry_state_sets_entry_on_new() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    high_today = pd.Series({"A": 55.0})
    low_today = pd.Series({"A": 49.0})
    open_today = pd.Series({"A": 50.0})
    ep, th, tl = update_entry_state(
        positions, entry_prices, trailing_highs, trailing_lows, high_today, low_today, open_today, dates[0]
    )
    # Day 0: had a position but no entry price set -> set it to the bar's open.
    assert ep["A"].iloc[0] == 50.0
    assert th["A"].iloc[0] == 55.0
    assert tl["A"].iloc[0] == 49.0


def test_update_entry_state_advances_trailing_high() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 55.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [50.0, 48.0]}, index=dates, dtype=float)
    high_today = pd.Series({"A": 55.0})
    low_today = pd.Series({"A": 47.0})
    open_today = pd.Series({"A": 51.0})
    _, th, tl = update_entry_state(
        positions, entry_prices, trailing_highs, trailing_lows, high_today, low_today, open_today, dates[1]
    )
    assert th["A"].iloc[1] == 55.0
    assert tl["A"].iloc[1] == 47.0


def test_update_entry_state_trailing_high_nan_safe() -> None:
    """np.fmax must ignore NaN on the prev_high side so the trailing high isn't poisoned."""
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    # entry_prices row 0 has a valid entry so the function uses the "open held" branch.
    entry_prices = pd.DataFrame({"A": [50.0, 50.0]}, index=dates, dtype=float)
    # prev_high is NaN on day 0; trailing_high for day 0 (the row the function reads from)
    # is NaN; but day 1's prior row's trailing_high is what's shifted-from.
    trailing_highs = pd.DataFrame({"A": [np.nan, 55.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [np.nan, 48.0]}, index=dates, dtype=float)
    high_today = pd.Series({"A": 60.0})
    low_today = pd.Series({"A": 50.0})
    open_today = pd.Series({"A": 51.0})
    _, th, tl = update_entry_state(
        positions, entry_prices, trailing_highs, trailing_lows, high_today, low_today, open_today, dates[1]
    )
    # Even though trailing_highs["A"].iloc[0] is NaN, the row at dates[1] is 55.0 already.
    # The function reads prev_high = trailing_highs["A"].shift(1).loc[dates[1]] = NaN.
    # np.fmax(NaN, 60.0) must equal 60.0, not NaN.
    assert th["A"].iloc[1] == 60.0
    # And for the trailing low: np.fmin(NaN, 50.0) must equal 50.0, not NaN.
    assert tl["A"].iloc[1] == 50.0


def test_stop_loss_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 90.0})  # -10% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(stop_loss_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0
    assert exits["A"].iloc[1] == "stop_loss"
    assert halt is False


def test_take_profit_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 115.0})  # +15% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(take_profit_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0
    assert exits["A"].iloc[1] == "take_profit"
    assert halt is False


def test_trailing_stop_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=3)
    positions = pd.DataFrame({"A": [100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 120.0, 120.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 110.0})  # drop 8.3% from high
    equity = pd.Series([100_000.0] * 3, index=dates, dtype=float)
    cfg = RiskConfig(trailing_stop_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["A"].iloc[2] == 0
    assert exits["A"].iloc[2] == "trailing_stop"
    assert halt is False


def test_max_drawdown_halts_and_flattens() -> None:
    dates = pd.bdate_range("2020-01-01", periods=4)
    positions = pd.DataFrame({"A": [100, 100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    closes = pd.Series({"A": 85.0})
    equity = pd.Series([100_000.0, 95_000.0, 80_000.0, 85_000.0], index=dates, dtype=float)
    cfg = RiskConfig(max_drawdown_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    # Drawdown reaches 20% on 2020-01-03; the function only acts on `today`
    # (the last bar) so prior bars are NOT retroactively rewritten.
    assert pos2["A"].iloc[3] == 0
    assert pos2["A"].iloc[2] == 100  # history preserved
    assert halt is True
    assert exits["A"].iloc[3] == "max_drawdown"


def test_max_drawdown_misaligned_equity_raises() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_lows = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 90.0})
    # Misaligned equity index — should raise.
    equity = pd.Series([100_000.0, 80_000.0], index=pd.bdate_range("2020-02-01", periods=2), dtype=float)
    cfg = RiskConfig(max_drawdown_pct=0.10)
    with pytest.raises(ValueError, match="align"):
        apply_risk_overlay(
            positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
        )


# ---- Short-side coverage using the two_day_positions fixture (Important #6) ----


def test_short_stop_loss_triggers_force_exit(two_day_positions: tuple) -> None:
    positions, entry_prices, trailing_highs, trailing_lows, _closes, equity = two_day_positions
    # Day 1: B short entry=200, close=220 -> (200/220)-1 = -9.1% (short loss).
    closes = pd.Series({"A": 55.0, "B": 220.0})
    cfg = RiskConfig(stop_loss_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["B"].iloc[1] == 0
    assert exits["B"].iloc[1] == "stop_loss"
    assert halt is False


def test_short_take_profit_triggers_force_exit(two_day_positions: tuple) -> None:
    positions, entry_prices, trailing_highs, trailing_lows, _closes, equity = two_day_positions
    # Day 1: B short entry=200, close=180 -> (200/180)-1 = +11.1% (short profit).
    closes = pd.Series({"A": 55.0, "B": 180.0})
    cfg = RiskConfig(take_profit_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["B"].iloc[1] == 0
    assert exits["B"].iloc[1] == "take_profit"
    assert halt is False


def test_short_trailing_stop_triggers_force_exit(two_day_positions: tuple) -> None:
    positions, entry_prices, trailing_highs, _th, _closes, equity = two_day_positions
    # For shorts: trailing stop fires when close / trailing_low >= (1 + trailing_stop_pct).
    # trailing_lows["B"] = 180 (price dropped to 180 on day 1).
    # day 1 close = 200 -> 200/180 = 1.111...; trailing_stop_pct = 0.10 -> breach.
    dates = positions.index
    trailing_lows = pd.DataFrame({"A": [55.0, 55.0], "B": [200.0, 180.0]}, index=dates, dtype=float)
    closes = pd.Series({"A": 55.0, "B": 200.0})
    cfg = RiskConfig(trailing_stop_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, trailing_lows, closes, equity, cfg
    )
    assert pos2["B"].iloc[1] == 0
    assert exits["B"].iloc[1] == "trailing_stop"
    assert halt is False