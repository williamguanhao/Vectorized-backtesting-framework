"""Tests for Monte Carlo simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import BacktestResult
from backtester.montecarlo import MonteCarloResult, simulate
from backtester.portfolio import PortfolioConfig


def _two_ticker_result(n: int = 200) -> BacktestResult:
    dates = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(42)
    a_ret = rng.normal(0.0005, 0.01, n)
    b_ret = rng.normal(0.0005, 0.01, n) * 0.5 + a_ret * 0.5  # correlated
    a_close = 100.0 * np.exp(np.cumsum(a_ret))
    b_close = 100.0 * np.exp(np.cumsum(b_ret))
    prices = {
        "A": pd.DataFrame(
            {"open": a_close, "high": a_close * 1.01, "low": a_close * 0.99,
             "close": a_close, "volume": [1_000_000] * n},
            index=dates,
        ),
        "B": pd.DataFrame(
            {"open": b_close, "high": b_close * 1.01, "low": b_close * 0.99,
             "close": b_close, "volume": [1_000_000] * n},
            index=dates,
        ),
    }
    positions = pd.DataFrame({"A": [100] * n, "B": [50] * n}, index=dates)
    equity = pd.Series(100_000.0 + np.arange(n) * 100.0, index=dates)
    weights = pd.DataFrame({"A": [0.5] * n, "B": [0.5] * n}, index=dates)
    return BacktestResult(
        strategy_name="mc_test",
        params={},
        period=(dates[0], dates[-1]),
        tickers=["A", "B"],
        equity=equity,
        positions=positions,
        weights=weights,
        trades=pd.DataFrame(),
        cash=equity.copy(),
        prices=prices,
        signals={"A": pd.Series([1] * n, index=dates), "B": pd.Series([1] * n, index=dates)},
        benchmark_equity=None,
        metrics=None,
        portfolio_config=PortfolioConfig(),
    )


def test_simulate_returns_montecarlo_result() -> None:
    out = simulate(_two_ticker_result(), n_simulations=50, horizon_days=60, seed=0)
    assert isinstance(out, MonteCarloResult)
    assert out.final_equity.shape == (50,)
    assert out.equity_paths.shape == (50, 60)
    assert out.probability_of_ruin >= 0.0
    assert out.probability_of_ruin <= 1.0


def test_simulate_block_bootstrap_preserves_shape() -> None:
    out = simulate(_two_ticker_result(), n_simulations=10, horizon_days=30, method="block_bootstrap", seed=0)
    assert out.confidence_bands[50].shape == (30,)


def test_simulate_mvn_preserves_correlation() -> None:
    """The empirical correlation of position returns in MVN draws should be close to historical."""
    res = _two_ticker_result()
    out = simulate(res, n_simulations=200, horizon_days=252, method="multivariate_normal", seed=0)
    # The empirical correlation matrix of the simulated paths should reflect the same
    # relationship between A and B as the historical data (both ~0.5 correlated).
    # We test that the off-diagonal is positive and within reasonable bounds.
    assert out.correlation_matrix.shape == (2, 2)
    corr = out.correlation_matrix.values
    assert corr[0, 1] > 0.2  # positive correlation preserved
    assert corr[0, 1] < 0.9  # but not perfect


def test_probability_of_ruin_monotonic_in_threshold() -> None:
    res = _two_ticker_result()
    p_low = simulate(res, n_simulations=200, horizon_days=100, seed=0, ruin_threshold=0.2).probability_of_ruin
    p_high = simulate(res, n_simulations=200, horizon_days=100, seed=0, ruin_threshold=0.8).probability_of_ruin
    # Higher threshold = harder to be "ruined" = lower probability.
    assert p_high <= p_low


def test_seed_reproducible() -> None:
    res = _two_ticker_result()
    a = simulate(res, n_simulations=50, horizon_days=50, seed=42)
    b = simulate(res, n_simulations=50, horizon_days=50, seed=42)
    np.testing.assert_array_equal(a.final_equity, b.final_equity)
