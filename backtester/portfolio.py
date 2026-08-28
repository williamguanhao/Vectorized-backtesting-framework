"""Portfolio configuration, sizing transforms, and rebalance cadence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

SizingMethod = Literal["equal_weight", "vol_target", "fixed_fractional"]
RebalanceCadence = Literal["on_signal", "daily", "weekly", "monthly"]


@dataclass(frozen=True)
class PortfolioConfig:
    initial_capital: float = 100_000.0
    position_sizing: SizingMethod = "equal_weight"
    target_vol: float | None = None
    fixed_fraction: float = 0.10
    max_positions: int | None = None
    target_gross_exposure: float = 1.0
    target_net_exposure: float = 1.0
    rebalance: RebalanceCadence = "on_signal"


def _log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def _realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling 20-day annualized realized vol of daily log returns."""
    return _log_returns(close).rolling(window).std() * np.sqrt(252)


def compute_weights(
    signals: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    config: PortfolioConfig,
) -> pd.DataFrame:
    """Convert raw {-1, 0, +1} signals into target weights.

    Pipeline:
    1. `max_positions` filter (keep top-N by |signal|).
    2. Sizing transform (`equal_weight` / `vol_target` / `fixed_fractional`).
    3. Net-exposure scaling to `target_net_exposure`, preserving the book's sign.
       Skipped for `fixed_fractional` (its per-position fraction is an absolute
       cap) and for rows whose net is exactly zero (a balanced long/short book).
    4. Gross-exposure CLAMP at `target_gross_exposure` — scaled down only, never
       up, so the gross budget is a hard leverage ceiling for every sizing mode.
    """
    weights = signals.astype(float).copy()
    tickers = list(weights.columns)

    # 1. Apply max_positions filter: zero out all but the top-|signal| positions.
    if config.max_positions is not None:
        ranked = weights.abs().rank(axis=1, ascending=False, method="first")
        weights = weights.where(ranked <= config.max_positions, 0.0)

    # 2. Apply sizing transform.
    if config.position_sizing == "fixed_fractional":
        # Each active position gets exactly `fixed_fraction` of capital, signed.
        # No net scaling: the per-position fraction is an absolute cap, and
        # scaling up to a net target would breach it.
        weights = np.sign(weights) * config.fixed_fraction
    else:
        if config.position_sizing == "vol_target":
            # Inverse-vol scaling per ticker.
            vol = pd.DataFrame(index=weights.index, columns=tickers, dtype=float)
            for t in tickers:
                vol[t] = _realized_vol(prices[t]["close"].reindex(weights.index))
            inv_vol = 1.0 / vol.replace(0, np.nan)
            weights = weights * inv_vol
            weights = weights.fillna(0.0)
        # 3. Scale the book to hit the target NET exposure, preserving sign.
        weights = _scale_to_net(weights, config.target_net_exposure)

    # 4. Clamp gross exposure at target_gross_exposure (scale down only).
    return _clamp_gross(weights, config.target_gross_exposure)


def _scale_to_net(weights: pd.DataFrame, target_net: float) -> pd.DataFrame:
    """Scale each row so its net exposure magnitude equals ``target_net``.

    The row's original sign is preserved (a net-short book stays net-short).
    Rows whose net is exactly zero (e.g. a balanced long/short book) are left
    untouched, since no positive scalar can move a zero net to a non-zero one.
    """
    abs_net = weights.sum(axis=1).abs()
    scale = (target_net / abs_net.where(abs_net > 0, 1.0)).where(abs_net > 0, 1.0)
    return weights.mul(scale, axis=0)


def _clamp_gross(weights: pd.DataFrame, target_gross: float) -> pd.DataFrame:
    """Clamp each row's gross exposure at ``target_gross``.

    This is a one-sided cap: rows above the target are scaled down, rows below
    it are left alone. Using a clamp (rather than a two-sided normalization)
    guarantees ``sum(|w|) <= target_gross`` for every row, which is what makes
    the gross budget a real leverage limit.
    """
    gross = weights.abs().sum(axis=1)
    scale = np.minimum(1.0, target_gross / gross.where(gross > 0, 1.0))
    return weights.mul(scale, axis=0)


def apply_rebalance_cadence(
    weights: pd.DataFrame, dates: pd.DatetimeIndex, cadence: RebalanceCadence
) -> pd.DataFrame:
    """Carry target weights forward on non-rebalance days.

    Semantics:
    - `on_signal`: target weight on each day is the raw signal-derived weight.
      The engine only trades when the resulting target shares differ from current
      shares (after price drift), so a stable signal produces no trades.
    - `daily`: target weights carry forward unchanged (always rebalance to target).
    - `weekly` / `monthly`: target at each bar equals the LAST weight from the
      PREVIOUS ISO week / month. For the first period, target = day 0's weight.
    """
    if cadence in ("on_signal", "daily"):
        return weights.copy()
    period = "W" if cadence == "weekly" else "ME"
    periods = weights.index.to_period(period)
    out = weights.copy()
    prev_target = weights.iloc[0].copy()
    current_period = periods[0]
    for i in range(1, len(weights)):
        if periods[i] != current_period:
            prev_target = weights.iloc[i - 1].copy()
            current_period = periods[i]
        out.iloc[i] = prev_target
    return out