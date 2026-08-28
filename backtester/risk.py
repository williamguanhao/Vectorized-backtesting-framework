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
    trailing_lows: pd.DataFrame,
    high_today: pd.Series,
    low_today: pd.Series,
    open_today: pd.Series,
    today: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Set entry_price on newly-opened positions; advance trailing_high / trailing_low.

    A position is "newly opened" if shares != 0 at `today` but entry_price is NaN
    or 0. trailing_high is the running max(high) from entry through today;
    trailing_low is the running min(low) from entry through today.
    Newly-opened positions are seeded with entry_price = open_today[col] and the
    trailing extremes use the bar's high / low.
    """
    ep = entry_prices.copy()
    th = trailing_highs.copy()
    tl = trailing_lows.copy()

    for col in positions.columns:
        shares = positions[col].loc[today]
        prev_entry = ep[col].shift(1).loc[today]
        prev_high = th[col].shift(1).loc[today]
        prev_low = tl[col].shift(1).loc[today]
        if shares != 0 and (pd.isna(prev_entry) or prev_entry == 0):
            ep.at[today, col] = open_today[col]
            th.at[today, col] = high_today[col]
            tl.at[today, col] = low_today[col]
        elif shares != 0:
            # Position open: ensure entry preserved, advance trailing extremes.
            ep.at[today, col] = prev_entry
            th.at[today, col] = float(np.fmax(prev_high, high_today[col]))
            tl.at[today, col] = float(np.fmin(prev_low, low_today[col]))
        else:
            # Position closed: clear entry and trailing extremes.
            ep.at[today, col] = np.nan
            th.at[today, col] = np.nan
            tl.at[today, col] = np.nan
    return ep, th, tl


def apply_risk_overlay(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    trailing_lows: pd.DataFrame,
    closes_today: pd.Series,
    equity: pd.Series,
    risk_config: RiskConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Apply per-position and portfolio-level risk rules for the current bar.

    Returns (modified_positions, exit_reasons_dataframe, halt_flag).
    exit_reasons_dataframe has columns for each ticker with values
    in {None, 'stop_loss', 'take_profit', 'trailing_stop', 'max_drawdown'}.

    `closes_today` must be a Series indexed by ticker (not by date).
    """
    pos = positions.copy()
    reasons = pd.DataFrame("", index=pos.index, columns=pos.columns)

    today = pos.index[-1]

    # 1. Per-position stops.
    for col in pos.columns:
        shares = pos[col].loc[today]
        entry = entry_prices[col].loc[today]
        high = trailing_highs[col].loc[today]
        low = trailing_lows[col].loc[today]
        close = closes_today[col]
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
        if risk_config.trailing_stop_pct is not None:
            if shares > 0 and not pd.isna(high) and high > 0:
                trail_ret = (close / high) - 1.0
                if trail_ret <= -risk_config.trailing_stop_pct:
                    pos.at[today, col] = 0
                    reasons.at[today, col] = "trailing_stop"
                    continue
            elif shares < 0 and not pd.isna(low) and low > 0:
                trail_ret = (close / low) - 1.0
                if trail_ret >= risk_config.trailing_stop_pct:
                    pos.at[today, col] = 0
                    reasons.at[today, col] = "trailing_stop"
                    continue

    # 2. Portfolio max drawdown circuit breaker (single-bar check at the loop end).
    halt = False
    if risk_config.max_drawdown_pct is not None:
        if not equity.index.equals(pos.index):
            raise ValueError("equity index must align with positions index for max-drawdown check")
        peak = equity.cummax()
        dd = (equity / peak) - 1.0
        if dd.loc[today] <= -risk_config.max_drawdown_pct:
            for col in pos.columns:
                if pos.at[today, col] != 0:
                    pos.at[today, col] = 0
                    if reasons.at[today, col] == "":
                        reasons.at[today, col] = "max_drawdown"
            halt = True

    return pos, reasons, halt