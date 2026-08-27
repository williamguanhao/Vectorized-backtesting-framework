"""Risk overlay: stop-loss, take-profit, trailing stop, max drawdown circuit breaker."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskConfig:
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    max_drawdown_pct: float | None = None


def update_entry_state(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    high_today: pd.Series,
    today: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set entry_price on newly-opened positions; advance trailing_high.

    A position is "newly opened" if shares != 0 at `today` but entry_price is NaN
    or 0. trailing_high is the running max(high) from entry through today.
    """
    ep = entry_prices.copy()
    th = trailing_highs.copy()

    for col in positions.columns:
        shares = positions[col].loc[today]
        prev_entry = ep[col].shift(1).loc[today]
        prev_high = th[col].shift(1).loc[today]
        if shares != 0 and (pd.isna(prev_entry) or prev_entry == 0):
            ep.at[today, col] = high_today[col]
            th.at[today, col] = high_today[col]
        elif shares != 0:
            # Position open: ensure entry preserved, advance trailing high.
            ep.at[today, col] = prev_entry
            th.at[today, col] = max(prev_high, high_today[col])
        else:
            # Position closed: clear entry and trailing high.
            ep.at[today, col] = np.nan
            th.at[today, col] = np.nan
    return ep, th


def apply_risk_overlay(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    closes_today: pd.Series,
    equity: pd.Series,
    risk_config: RiskConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Apply per-position and portfolio-level risk rules for the current bar.

    Returns (modified_positions, exit_reasons_dataframe, halt_flag).
    exit_reasons_dataframe has columns for each ticker with values
    in {None, 'stop_loss', 'take_profit', 'trailing_stop', 'max_drawdown'}.
    """
    pos = positions.copy()
    reasons = pd.DataFrame("", index=pos.index, columns=pos.columns)

    today = pos.index[-1]

    # 1. Per-position stops.
    for col in pos.columns:
        shares = pos[col].loc[today]
        entry = entry_prices[col].loc[today]
        high = trailing_highs[col].loc[today]
        close = closes_today.loc[today] if today in closes_today.index else closes_today[col]
        if shares == 0 or pd.isna(entry) or entry == 0 or pd.isna(close):
            continue
        ret = (close / entry) - 1.0 if shares > 0 else (entry / close) - 1.0
        if risk_config.stop_loss_pct is not None and ret <= -risk_config.stop_loss_pct:
            pos.at[today, col] = 0
            reasons.at[today, col] = "stop_loss"
            continue
        if risk_config.take_profit_pct is not None and ret >= risk_config.take_profit_pct:
            pos.at[today, col] = 0
            reasons.at[today, col] = "take_profit"
            continue
        if risk_config.trailing_stop_pct is not None and not pd.isna(high) and high > 0:
            trail_ret = (close / high) - 1.0 if shares > 0 else (high / close) - 1.0
            if trail_ret <= -risk_config.trailing_stop_pct:
                pos.at[today, col] = 0
                reasons.at[today, col] = "trailing_stop"
                continue

    # 2. Portfolio max drawdown circuit breaker.
    halt = False
    if risk_config.max_drawdown_pct is not None:
        peak = equity.cummax()
        dd = (equity / peak) - 1.0
        breach = dd <= -risk_config.max_drawdown_pct
        if breach.any():
            first_breach = breach.idxmax()
            for ts in pos.index:
                if ts >= first_breach:
                    for col in pos.columns:
                        if pos.at[ts, col] != 0:
                            pos.at[ts, col] = 0
                            if reasons.at[ts, col] == "":
                                reasons.at[ts, col] = "max_drawdown"
            halt = True

    return pos, reasons, halt
