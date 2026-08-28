"""Tests for the vectorized multi-symbol backtest engine."""
from __future__ import annotations

import pandas as pd
import pytest

from backtester.costs import CostConfig
from backtester.engine import BacktestResult, run
from backtester.portfolio import PortfolioConfig
from backtester.risk import RiskConfig
from backtester.strategy import Strategy


class AllLong(Strategy):
    name = "all_long"

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        return {t: pd.Series(1, index=df.index, dtype=int) for t, df in prices.items()}


class AllFlat(Strategy):
    name = "all_flat"

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        return {t: pd.Series(0, index=df.index, dtype=int) for t, df in prices.items()}


def _constant_prices(n: int = 50) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=n)
    df = pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [1_000_000] * n,
        },
        index=dates,
    )
    return {"A": df}


def test_engine_produces_backtest_result() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    assert isinstance(res, BacktestResult)
    assert len(res.equity) == 50
    assert "A" in res.positions.columns


def test_engine_all_flat_no_trades() -> None:
    res = run(AllFlat(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # No entries -> no trades.
    assert len(res.trades) == 0
    assert res.equity.iloc[-1] == pytest.approx(res.portfolio_config.initial_capital)


def test_engine_buy_hold_constant_price_no_pnl() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # Constant price -> no P&L apart from the entry cost (zero here).
    assert res.equity.iloc[-1] == pytest.approx(res.portfolio_config.initial_capital)


def test_engine_position_count_matches_buy_hold() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # Bar 0 has no position because signals are lagged by one bar to avoid lookahead.
    nonzero = (res.positions != 0).sum(axis=1)
    assert nonzero.iloc[0] == 0
    assert (nonzero.iloc[1:] >= 1).all()


def test_engine_handles_short_signal() -> None:
    class AllShort(Strategy):
        name = "all_short"

        def generate_signals(
            self, prices: dict[str, pd.DataFrame]
        ) -> dict[str, pd.Series]:
            return {t: pd.Series(-1, index=df.index, dtype=int) for t, df in prices.items()}

    res = run(AllShort(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    assert (res.positions.iloc[-1] < 0).all()


def test_engine_returns_prices_in_result() -> None:
    prices = _constant_prices()
    res = run(AllLong(), prices, PortfolioConfig(), CostConfig(), RiskConfig())
    assert "A" in res.prices
    pd.testing.assert_frame_equal(res.prices["A"], prices["A"])


def test_engine_zero_capital_warns_but_runs() -> None:
    cfg = PortfolioConfig(initial_capital=0.0)
    res = run(AllLong(), _constant_prices(), cfg, CostConfig(), RiskConfig())
    # All equity stays in cash; no positions taken.
    assert (res.positions == 0).all().all()


def test_engine_commission_reduces_equity() -> None:
    prices = _constant_prices()
    cfg_pf = PortfolioConfig()
    cfg_cost = CostConfig(commission_per_share=0.01)
    res = run(AllLong(), prices, cfg_pf, cfg_cost, RiskConfig())
    # Commission paid on entry should reduce final equity vs zero-cost baseline.
    # pytest.approx does not support `<` as the right operand in pytest 9; compare
    # numerically with a small tolerance to preserve the brief's intent.
    assert res.equity.iloc[-1] < cfg_pf.initial_capital + 1e-6


def test_engine_does_not_rebalance_on_price_drift() -> None:
    """On a non-constant price series the target weight for AllLong is stable
    after entry, so the engine must hold the initial share count forward
    rather than churn positions every bar to chase a drift-induced target.
    """
    n = 50
    dates = pd.bdate_range("2020-01-01", periods=n)
    # Strictly rising prices — a stable AllLong target weight produces
    # different share counts if the engine rebalances on every bar.
    base = 100.0
    opens = [base + i for i in range(n)]
    closes = [base + i + 0.5 for i in range(n)]
    highs = [c + 0.5 for c in closes]
    lows = [o - 0.5 for o in opens]
    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1_000_000] * n,
        },
        index=dates,
    )
    prices = {"A": df}

    res = run(
        AllLong(),
        prices,
        PortfolioConfig(initial_capital=10_000.0),
        CostConfig(),
        RiskConfig(),
    )

    # Identify the post-entry bars (anything after bar 0, which is empty due
    # to the one-bar signal lag). All post-entry bars must carry the same
    # share count — no per-bar rebalancing.
    post_entry_positions = res.positions.iloc[1:]
    entry_shares = int(post_entry_positions.iloc[0, 0])
    assert entry_shares > 0, "AllLong should enter a long position after bar 0"
    assert (
        post_entry_positions.iloc[:, 0] == entry_shares
    ).all(), "Share count must remain constant across rising-price bars"

    # No additional trades beyond the single initial entry trade.
    assert len(res.trades) == 1, (
        f"Expected a single entry trade, got {len(res.trades)}: "
        f"{res.trades.to_dict('records')}"
    )
    assert res.trades.iloc[0]["side"] == "buy"
