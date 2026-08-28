"""Performance and risk metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from backtester.constants import TRADING_DAYS_PER_YEAR

if TYPE_CHECKING:
    from backtester.engine import BacktestResult


@dataclass
class MetricsReport:
    # Returns
    total_return: float = 0.0
    cagr: float = 0.0
    volatility_annual: float = 0.0
    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None

    # Drawdown
    max_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    current_drawdown: float = 0.0

    # Trades
    total_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    expectancy: float = 0.0
    avg_holding_period_days: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    long_trade_count: int = 0
    short_trade_count: int = 0
    long_avg_pnl: float = 0.0
    short_avg_pnl: float = 0.0

    # Exposure
    avg_gross_exposure: float = 0.0
    avg_net_exposure: float = 0.0
    time_in_market: float = 0.0
    per_symbol_pnl: dict[str, float] = field(default_factory=dict)

    # Benchmark
    alpha: float | None = None
    beta: float | None = None
    information_ratio: float | None = None
    up_capture: float | None = None
    down_capture: float | None = None


def _annualized_return(daily_returns: pd.Series) -> float:
    n = len(daily_returns)
    if n == 0:
        return 0.0
    total = (1 + daily_returns).prod() - 1
    years = n / TRADING_DAYS_PER_YEAR
    return (1 + total) ** (1 / years) - 1 if years > 0 else 0.0


def _drawdowns(equity: pd.Series) -> tuple[pd.Series, float, int, float]:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min()) if not dd.empty else 0.0
    # Duration: longest stretch below previous peak.
    is_below = dd < 0
    groups = (~is_below).cumsum()
    durations = is_below.groupby(groups).sum()
    max_duration = int(durations.max()) if not durations.empty else 0
    current_dd = float(dd.iloc[-1]) if not dd.empty else 0.0
    return dd, max_dd, max_duration, current_dd


def compute(
    result: "BacktestResult",
    benchmark_equity: pd.Series | None = None,
    risk_free: float = 0.0,
) -> MetricsReport:
    """Compute full metrics report for a backtest result."""
    equity = result.equity
    daily_ret = equity.pct_change().fillna(0.0)
    n = len(equity)

    m = MetricsReport()
    m.total_return = float(equity.iloc[-1] / equity.iloc[0] - 1) if equity.iloc[0] != 0 else 0.0
    m.cagr = _annualized_return(daily_ret)

    vol = daily_ret.std()
    m.volatility_annual = float(vol * np.sqrt(TRADING_DAYS_PER_YEAR))
    if vol > 0:
        m.sharpe = float((daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR) / vol * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        m.sharpe = 0.0

    downside = daily_ret[daily_ret < 0].std()
    if downside and downside > 0:
        m.sortino = float((daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR) / downside * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        m.sortino = None

    dd, max_dd, max_dur, cur_dd = _drawdowns(equity)
    m.max_drawdown = max_dd
    m.max_drawdown_duration_days = max_dur
    m.current_drawdown = cur_dd
    if max_dd != 0:
        m.calmar = float(m.cagr / abs(max_dd))

    # Trades.
    trades = result.trades
    if not trades.empty and "pnl" in trades.columns:
        pnls = trades["pnl"].dropna()
        round_trips = pnls[pnls != 0]  # filter out entry-only legs
        m.total_trades = int(len(round_trips))
        if len(round_trips) > 0:
            wins = round_trips[round_trips > 0]
            losses = round_trips[round_trips < 0]
            m.win_rate = float(len(wins) / len(round_trips))
            gross_win = float(wins.sum()) if len(wins) > 0 else 0.0
            gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
            m.profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
            m.avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            m.avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
            m.win_loss_ratio = float(abs(m.avg_win / m.avg_loss)) if m.avg_loss != 0 else float("inf")
            m.expectancy = float(round_trips.mean())
            m.best_trade = float(round_trips.max())
            m.worst_trade = float(round_trips.min())
        if "side" in trades.columns:
            entries = trades[trades["side"].isin(["buy", "sell"])]
            m.long_trade_count = int((entries["side"] == "buy").sum())
            m.short_trade_count = int((entries["side"] == "sell").sum())

    # Exposure.
    if not result.weights.empty:
        m.avg_gross_exposure = float(result.weights.abs().sum(axis=1).mean())
        m.avg_net_exposure = float(result.weights.sum(axis=1).mean())
        m.time_in_market = float((result.weights.abs().sum(axis=1) > 0).mean())

    # Per-symbol P&L from trades.
    if not trades.empty and "ticker" in trades.columns and "pnl" in trades.columns:
        m.per_symbol_pnl = {
            t: float(g["pnl"].dropna().sum())
            for t, g in trades.groupby("ticker")
        }

    # Benchmark comparison.
    if benchmark_equity is not None and len(benchmark_equity) == n:
        bench_ret = benchmark_equity.pct_change().fillna(0.0)
        cov = np.cov(daily_ret.values, bench_ret.values)
        var_bench = float(cov[1, 1])
        m.beta = float(cov[0, 1] / var_bench) if var_bench > 0 else None
        if m.beta is not None:
            m.alpha = float(
                (daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR)
                - m.beta * (bench_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR)
            ) * TRADING_DAYS_PER_YEAR
            active = daily_ret - bench_ret
            if active.std() > 0:
                m.information_ratio = float(active.mean() / active.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
            up = bench_ret > 0
            down = bench_ret < 0
            if up.any():
                m.up_capture = float(daily_ret[up].mean() / bench_ret[up].mean()) if bench_ret[up].mean() != 0 else None
            if down.any():
                m.down_capture = float(daily_ret[down].mean() / bench_ret[down].mean()) if bench_ret[down].mean() != 0 else None

    return m
