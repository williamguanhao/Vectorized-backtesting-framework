"""Tests for risk overlays: stop-loss, take-profit, trailing stop, max drawdown."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.risk import RiskConfig, apply_risk_overlay, update_entry_state


@pytest.fixture
def two_day_positions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100], "B": [-50, -50]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    closes = pd.Series([55.0, 45.0], index=dates, dtype=float)  # day 0: +10%, day 1: -10%
    equity = pd.Series([100_000.0, 90_000.0], index=dates, dtype=float)
    return positions, entry_prices, trailing_highs, closes, equity


def test_update_entry_state_sets_entry_on_new() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    high_today = pd.Series({"A": 50.0})
    ep, th = update_entry_state(positions, entry_prices, trailing_highs, high_today, dates[0])
    # Day 0: had a position but no entry price set -> set it now.
    assert ep["A"].iloc[0] == 50.0
    assert th["A"].iloc[0] == 50.0


def test_update_entry_state_advances_trailing_high() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 55.0]}, index=dates, dtype=float)  # day 1 high = 55
    high_today = pd.Series({"A": 55.0})
    _, th = update_entry_state(positions, entry_prices, trailing_highs, high_today, dates[1])
    assert th["A"].iloc[1] == 55.0


def test_stop_loss_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series([100.0, 90.0], index=dates, dtype=float)  # -10% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(stop_loss_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0
    assert exits["A"].iloc[1] == "stop_loss"
    assert halt is False


def test_take_profit_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series([100.0, 115.0], index=dates, dtype=float)  # +15% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(take_profit_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0
    assert exits["A"].iloc[1] == "take_profit"
    assert halt is False


def test_trailing_stop_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=3)
    positions = pd.DataFrame({"A": [100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 120.0, 120.0]}, index=dates, dtype=float)
    closes = pd.Series([110.0, 120.0, 110.0], index=dates, dtype=float)  # drop 8.3% from high
    equity = pd.Series([100_000.0] * 3, index=dates, dtype=float)
    cfg = RiskConfig(trailing_stop_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[2] == 0
    assert exits["A"].iloc[2] == "trailing_stop"
    assert halt is False


def test_max_drawdown_halts_and_flattens() -> None:
    dates = pd.bdate_range("2020-01-01", periods=4)
    positions = pd.DataFrame({"A": [100, 100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    closes = pd.Series([100.0, 95.0, 80.0, 85.0], index=dates, dtype=float)
    equity = pd.Series([100_000.0, 95_000.0, 80_000.0, 85_000.0], index=dates, dtype=float)
    cfg = RiskConfig(max_drawdown_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    # After 20% drawdown (100 -> 80), all positions flat.
    assert (pos2.loc["2020-01-03":] == 0).all().all()
    assert halt is True
    assert exits["A"].iloc[2] == "max_drawdown"
