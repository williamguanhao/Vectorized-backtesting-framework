"""Vectorized multi-symbol portfolio backtest engine."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from backtester.costs import CostConfig, accrue_borrow, apply_costs
from backtester.portfolio import PortfolioConfig, apply_rebalance_cadence, compute_weights
from backtester.risk import RiskConfig, apply_risk_overlay, update_entry_state
from backtester.strategy import Strategy, validate_signals

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy_name: str
    params: dict[str, object]
    period: tuple[pd.Timestamp, pd.Timestamp]
    tickers: list[str]
    equity: pd.Series
    positions: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    cash: pd.Series
    prices: dict[str, pd.DataFrame]
    signals: dict[str, pd.Series]
    benchmark_equity: pd.Series | None = None
    metrics: object | None = None  # populated by metrics.compute (Task 10)
    portfolio_config: PortfolioConfig = field(default_factory=PortfolioConfig)


def _build_signal_frame(
    signals: dict[str, pd.Series], tickers: list[str]
) -> pd.DataFrame:
    """Stack per-ticker signal series into a wide DataFrame aligned to common index."""
    ref_index = signals[tickers[0]].index
    for t in tickers[1:]:
        ref_index = ref_index.intersection(signals[t].index)
    return pd.DataFrame({t: signals[t].reindex(ref_index) for t in tickers})


def run(
    strategy: Strategy,
    prices: dict[str, pd.DataFrame],
    portfolio_config: PortfolioConfig,
    cost_config: CostConfig,
    risk_config: RiskConfig,
) -> BacktestResult:
    """Run a vectorized multi-symbol backtest.

    Algorithm:
    1. Signals -> validate -> weight frame via ``compute_weights`` and
       ``apply_rebalance_cadence``.
    2. Lag weights by one bar (``weights.shift(1).fillna(0.0)``) so a signal
       known at close[N] fills at open[N+1]. This is the no-lookahead guard.
    3. Walk each bar at the open: carry cash forward, compute target shares
       from weights relative to portfolio value at today's open, execute
       non-zero deltas at open with commission + slippage (buys debit cash,
       sells credit cash regardless of long-close or short-open), update
       entry / trailing high / trailing low state, accrue short borrow,
       mark-to-close equity, then apply risk overlay to flatten any position
       whose stop / take-profit / trailing-stop / max-drawdown rule fired.
    4. Emit a ``BacktestResult`` containing the per-bar equity, positions,
       weights, cash, trade ledger, the original prices, and the raw signals.
    """
    if not prices:
        raise ValueError("prices dict must contain at least one ticker")

    tickers = list(prices)

    # 1. Signals.
    signals = strategy.generate_signals(prices)
    validate_signals(signals, prices)
    signal_df = _build_signal_frame(signals, tickers)

    # 2. Target weights from signals + portfolio config.
    weights = compute_weights(signal_df, prices, portfolio_config)
    weights = apply_rebalance_cadence(weights, weights.index, portfolio_config.rebalance)
    # Lag signals by one bar so a signal known at close[N] fills at open[N+1].
    # This avoids lookahead: a strategy cannot act on data it hasn't seen yet.
    weights = weights.shift(1).fillna(0.0)

    # 3. Initialize state.
    n_bars = len(weights)
    cash = np.full(n_bars, portfolio_config.initial_capital, dtype=float)
    shares = np.zeros((n_bars, len(tickers)), dtype=float)
    entry_prices = np.full((n_bars, len(tickers)), np.nan, dtype=float)
    trailing_highs = np.full((n_bars, len(tickers)), np.nan, dtype=float)
    trailing_lows = np.full((n_bars, len(tickers)), np.nan, dtype=float)
    equity = np.full(n_bars, portfolio_config.initial_capital, dtype=float)
    trade_log: list[dict[str, object]] = []
    halt = False

    def aligned(col: str) -> npt.NDArray[np.float64]:
        return np.column_stack(
            [prices[t][col].reindex(weights.index).to_numpy() for t in tickers]
        )

    closes = aligned("close")
    opens = aligned("open")
    highs = aligned("high")
    lows = aligned("low")

    dates = weights.index

    # 4. Walk bars.
    for i in range(n_bars):
        # State carried from previous bar.
        prev_shares = shares[i - 1].copy() if i > 0 else np.zeros(len(tickers))
        prev_cash = cash[i - 1] if i > 0 else portfolio_config.initial_capital

        # Portfolio value at the OPEN of bar i: prev cash + market value of
        # positions we already hold at today's open. This is the budget we
        # use to size new orders. Holding positions do NOT add to deployable
        # cash; only the open value of held shares is included.
        portfolio_value_at_open = prev_cash + float((prev_shares * opens[i]).sum())

        # Start-of-bar cash; trades will modify it during this iteration.
        cash[i] = prev_cash

        # Halted: positions frozen, no new orders. Mark to close for equity.
        if halt:
            shares[i] = prev_shares
            equity[i] = cash[i] + float((prev_shares * closes[i]).sum())
            continue

        # Determine target shares from weights.
        target_weights = weights.iloc[i].to_numpy()
        prev_target_weights = (
            weights.iloc[i - 1].to_numpy() if i > 0 else np.zeros(len(tickers))
        )
        weights_changed = not np.allclose(target_weights, prev_target_weights)
        if weights_changed:
            target_value = target_weights * portfolio_value_at_open
            valid = opens[i] > 0
            target_shares = np.where(
                valid,
                np.round(target_value / np.where(valid, opens[i], 1.0)).astype(int),
                0,
            )
            # share change of each ticker
            deltas = target_shares - prev_shares.astype(int)
        else:
            # Hold previous share count forward; no order flow this bar.
            target_shares = prev_shares.astype(int)
            deltas = np.zeros(len(tickers), dtype=int)

        # Execute each non-zero delta at today's open.
        for j, delta in enumerate(deltas):
            delta_int = int(delta)
            if delta_int == 0:
                continue
            side: Literal["buy", "sell"] = "buy" if delta_int > 0 else "sell"
            prev_shares_j = int(prev_shares[j])

            if side == "buy":
                # Clipped by available cash; never buy more than we can pay.
                # Iteratively account for commission: cost = shares * fill + comm.
                # Use a quick estimate; if it overflows cash, retry clipped.
                fill_price, commission = apply_costs(
                    abs(delta_int), side, float(opens[i, j]), cost_config
                )
                target_shares_for_buy = delta_int
                if cash[i] < target_shares_for_buy * fill_price + commission:
                    # Solve: shares * fill + commission <= cash; shares integer.
                    affordable = int(
                        max((cash[i] - commission) // fill_price, 0)
                    )
                    if affordable <= 0:
                        # Can't afford even one share — keep current position.
                        target_shares[j] = prev_shares_j
                        continue
                    target_shares_for_buy = affordable
                    fill_price, commission = apply_costs(
                        target_shares_for_buy, side, float(opens[i, j]), cost_config
                    )
                cash[i] -= target_shares_for_buy * fill_price + commission
                new_shares_j = prev_shares_j + target_shares_for_buy
                target_shares[j] = new_shares_j
                trade_log.append(
                    {
                        "date": dates[i],
                        "ticker": tickers[j],
                        "shares": int(target_shares_for_buy),
                        "side": "buy",
                        "fill_price": float(fill_price),
                        "commission": float(commission),
                        "reason": "signal",
                    }
                )
            else:
                # Sell (close long OR open short): always credit cash with
                # proceeds. Short positions become negative share counts and
                # borrow is accrued daily in the next block.
                target_shares_for_sell = abs(delta_int)
                fill_price, commission = apply_costs(
                    target_shares_for_sell, side, float(opens[i, j]), cost_config
                )
                cash[i] += target_shares_for_sell * fill_price - commission
                new_shares_j = prev_shares_j - target_shares_for_sell
                target_shares[j] = new_shares_j
                trade_log.append(
                    {
                        "date": dates[i],
                        "ticker": tickers[j],
                        "shares": int(-target_shares_for_sell),
                        "side": "sell",
                        "fill_price": float(fill_price),
                        "commission": float(commission),
                        "reason": "signal",
                    }
                )

        # Set current shares for this bar.
        current_shares = target_shares.astype(float)
        shares[i] = current_shares

        # Update entry / trailing-high / trailing-low state.
        high_today = pd.Series({tickers[j]: float(highs[i, j]) for j in range(len(tickers))})
        low_today = pd.Series({tickers[j]: float(lows[i, j]) for j in range(len(tickers))})
        open_today = pd.Series({tickers[j]: float(opens[i, j]) for j in range(len(tickers))})
        ep_df = pd.DataFrame(entry_prices[: i + 1], index=dates[: i + 1], columns=tickers)
        th_df = pd.DataFrame(trailing_highs[: i + 1], index=dates[: i + 1], columns=tickers)
        tl_df = pd.DataFrame(trailing_lows[: i + 1], index=dates[: i + 1], columns=tickers)
        pos_df = pd.DataFrame(shares[: i + 1], index=dates[: i + 1], columns=tickers)
        ep_df, th_df, tl_df = update_entry_state(
            pos_df, ep_df, th_df, tl_df, high_today, low_today, open_today, dates[i]
        )
        entry_prices[i] = ep_df.iloc[-1].to_numpy()
        trailing_highs[i] = th_df.iloc[-1].to_numpy()
        trailing_lows[i] = tl_df.iloc[-1].to_numpy()

        # Accrue short borrow cost.
        for j in range(len(tickers)):
            if current_shares[j] < 0:
                cash[i] -= accrue_borrow(
                    int(-current_shares[j]), float(closes[i, j]), cost_config
                )

        # Mark to close for equity.
        equity[i] = cash[i] + float((current_shares * closes[i]).sum())

        # Apply risk overlay (uses close-of-bar exits).
        closes_today = pd.Series(
            {tickers[j]: float(closes[i, j]) for j in range(len(tickers))}
        )
        eq_so_far = pd.Series(equity[: i + 1], index=dates[: i + 1])
        pos_df = pd.DataFrame(shares[: i + 1], index=dates[: i + 1], columns=tickers)
        ep_df_now = pd.DataFrame(entry_prices[: i + 1], index=dates[: i + 1], columns=tickers)
        th_df_now = pd.DataFrame(trailing_highs[: i + 1], index=dates[: i + 1], columns=tickers)
        tl_df_now = pd.DataFrame(trailing_lows[: i + 1], index=dates[: i + 1], columns=tickers)
        pos_df, reasons, halt_now = apply_risk_overlay(
            pos_df,
            ep_df_now,
            th_df_now,
            tl_df_now,
            closes_today,
            eq_so_far,
            risk_config,
        )
        # Risk-overlay exit handling: flatten at today's close.
        for j in range(len(tickers)):
            r = reasons.iloc[-1, j]
            if r and r != "" and current_shares[j] != 0:
                exit_price = float(closes[i, j])
                ep = entry_prices[i, j]
                pnl = 0.0 if pd.isna(ep) else (exit_price - float(ep)) * int(current_shares[j])
                # Credit/debit cash for the closure at today's close.
                # For longs: sell the held shares (credit cash).
                # For shorts: buy to cover the short (debit cash).
                cs = int(current_shares[j])
                if cs > 0:
                    cash[i] += cs * exit_price
                else:
                    cash[i] -= (-cs) * exit_price
                trade_log.append(
                    {
                        "date": dates[i],
                        "ticker": tickers[j],
                        "shares": int(-cs),
                        "side": "sell" if cs > 0 else "buy",
                        "fill_price": float(exit_price),
                        "commission": 0.0,
                        "reason": str(r),
                        "pnl": float(pnl),
                    }
                )
                shares[i, j] = 0.0
                entry_prices[i, j] = np.nan
                trailing_highs[i, j] = np.nan
                trailing_lows[i, j] = np.nan
        equity[i] = cash[i] + float((shares[i] * closes[i]).sum())
        if halt_now:
            halt = True

    # 5. Build result.
    equity_s = pd.Series(equity, index=dates, name="equity")
    cash_s = pd.Series(cash, index=dates, name="cash")
    positions_df = pd.DataFrame(shares, index=dates, columns=tickers)
    weights_df = weights.copy()
    trades_df = pd.DataFrame(trade_log)
    if trades_df.empty:
        trades_df = pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "shares",
                "side",
                "fill_price",
                "commission",
                "reason",
                "pnl",
            ]
        )
    else:
        trades_df = trades_df.set_index("date") if "date" in trades_df.columns else trades_df

    return BacktestResult(
        strategy_name=strategy.name,
        params=strategy.params,
        period=(dates[0], dates[-1]),
        tickers=tickers,
        equity=equity_s,
        positions=positions_df,
        weights=weights_df,
        trades=trades_df,
        cash=cash_s,
        prices=prices,
        signals=signals,
        benchmark_equity=None,
        metrics=None,
        portfolio_config=portfolio_config,
    )