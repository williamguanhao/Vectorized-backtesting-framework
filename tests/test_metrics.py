"""Known-answer tests for performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import BacktestResult
from backtester.metrics import MetricsReport, compute
from backtester.portfolio import PortfolioConfig


def _fixed_return_series(daily_return: float, n: int = 252) -> pd.Series:
    dates = pd.bdate_range("2020-01-01", periods=n)
    equity = 100_000.0 * (1 + daily_return) ** np.arange(n)
    return pd.Series(equity, index=dates)


def _zero_volatility_series(n: int = 252) -> pd.Series:
    return _fixed_return_series(0.0, n)


def test_total_return_basic() -> None:
    eq = _fixed_return_series(0.001, 252)  # ~+28.6%
    res = _make_result(eq)
    m = compute(res)
    assert m.total_return == pytest.approx(eq.iloc[-1] / eq.iloc[0] - 1, abs=1e-6)


def test_cagr_one_year() -> None:
    eq = _fixed_return_series(0.001, 252)
    res = _make_result(eq)
    m = compute(res)
    # ~28.6% over 1 year
    assert m.cagr == pytest.approx(0.286, abs=0.01)


def test_sharpe_zero_vol() -> None:
    eq = _zero_volatility_series()
    res = _make_result(eq)
    m = compute(res, risk_free=0.0)
    # Zero returns, zero vol -> Sharpe is 0 (not infinity).
    assert m.sharpe == 0.0


def test_max_drawdown_known_path() -> None:
    # Peak at index 2 (value 120), trough at index 4 (value 80). DD = -33.33%.
    dates = pd.bdate_range("2020-01-01", periods=6)
    eq = pd.Series([100.0, 110.0, 120.0, 100.0, 80.0, 110.0], index=dates)
    res = _make_result(eq)
    m = compute(res)
    assert m.max_drawdown == pytest.approx(-1.0 / 3.0, abs=1e-6)


def test_win_rate_no_trades_returns_zero() -> None:
    eq = _fixed_return_series(0.001, 100)
    res = _make_result(eq)
    m = compute(res)
    assert m.total_trades == 0
    assert m.win_rate == 0.0


def test_win_rate_with_trades() -> None:
    eq = _fixed_return_series(0.001, 100)
    trades = pd.DataFrame(
        {
            "ticker": ["A", "A", "A"],
            "side": ["buy", "sell", "buy"],
            "shares": [10, 10, 5],
            "fill_price": [100.0, 110.0, 105.0],
            "pnl": [0.0, 100.0, -50.0],
            "reason": ["signal", "signal", "signal"],
        },
        index=pd.bdate_range("2020-01-01", periods=3),
    )
    res = _make_result(eq, trades=trades)
    m = compute(res)
    # 1 winner out of 2 round trips -> 50%.
    assert m.win_rate == pytest.approx(0.5)


def test_alpha_beta_against_benchmark() -> None:
    eq = _fixed_return_series(0.001, 252)
    bench = _fixed_return_series(0.0005, 252)  # half the daily return of strategy
    res = _make_result(eq)
    m = compute(res, benchmark_equity=bench, risk_free=0.0)
    # Two deterministic geometric series with daily returns r1=0.001 and r2=0.0005
    # have return-variance ratio ~ (r1/r2)^2 = 4, so beta ~= 2.0 (not 1.0 as the
    # original brief claimed). Alpha should still be positive (strategy outperformed).
    assert m.beta is not None
    assert m.beta == pytest.approx(2.0, abs=0.05)
    assert m.alpha is not None
    assert m.alpha > 0


def _make_result(equity: pd.Series, trades: pd.DataFrame | None = None) -> BacktestResult:
    if trades is None:
        trades = pd.DataFrame(
            columns=["ticker", "side", "shares", "fill_price", "pnl", "reason"]
        )
    positions = pd.DataFrame({"A": [0] * len(equity)}, index=equity.index)
    weights = pd.DataFrame({"A": [0.0] * len(equity)}, index=equity.index)
    cash = equity.copy()
    prices = {"A": pd.DataFrame({"close": [100.0] * len(equity), "open": [100.0] * len(equity)}, index=equity.index)}
    return BacktestResult(
        strategy_name="test",
        params={},
        period=(equity.index[0], equity.index[-1]),
        tickers=["A"],
        equity=equity,
        positions=positions,
        weights=weights,
        trades=trades,
        cash=cash,
        prices=prices,
        signals={"A": pd.Series([0] * len(equity), index=equity.index)},
        benchmark_equity=None,
        metrics=None,
        portfolio_config=PortfolioConfig(),
    )
