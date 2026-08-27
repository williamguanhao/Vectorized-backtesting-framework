"""Tests for the Strategy abstract base class and signal contract."""
from __future__ import annotations

import pandas as pd
import pytest

from backtester.exceptions import StrategyError
from backtester.strategy import Strategy, validate_signals


class AlwaysLong(Strategy):
    name = "always_long"

    def generate_signals(self, prices):
        return {t: pd.Series(1, index=df.index, dtype=int) for t, df in prices.items()}


def test_strategy_is_abstract() -> None:
    with pytest.raises(TypeError):
        Strategy()  # type: ignore[abstract]


def test_subclass_runs_and_returns_signals(toy_prices) -> None:
    strat = AlwaysLong()
    sigs = strat.generate_signals(toy_prices)
    assert set(sigs.keys()) == {"AAPL", "MSFT"}
    for s in sigs.values():
        assert (s == 1).all()


def test_validate_signals_accepts_valid() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([1, 0, -1, 0, 1], index=idx, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx)}
    validate_signals(sigs, prices)  # should not raise


def test_validate_signals_rejects_out_of_range() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([2, 0, -1, 0, 1], index=idx, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx)}
    with pytest.raises(StrategyError, match="invalid signal"):
        validate_signals(sigs, prices)


def test_validate_signals_rejects_missing_ticker() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([1] * 5, index=idx, dtype=int)}
    prices = {
        "A": pd.DataFrame({"close": [1.0] * 5}, index=idx),
        "B": pd.DataFrame({"close": [1.0] * 5}, index=idx),
    }
    with pytest.raises(StrategyError, match="missing"):
        validate_signals(sigs, prices)


def test_validate_signals_rejects_index_mismatch() -> None:
    idx1 = pd.bdate_range("2020-01-01", periods=5)
    idx2 = pd.bdate_range("2020-01-02", periods=5)
    sigs = {"A": pd.Series([1] * 5, index=idx1, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx2)}
    with pytest.raises(StrategyError, match="index"):
        validate_signals(sigs, prices)


def test_default_hooks_are_noops(toy_prices) -> None:
    strat = AlwaysLong()
    # Should not raise.
    strat.on_start(toy_prices)
    strat.on_bar(pd.Timestamp("2020-01-01"), toy_prices)