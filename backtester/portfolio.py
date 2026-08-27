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
    """Convert raw {-1, 0, +1} signals into target weights."""
    weights = signals.astype(float).copy()
    tickers = list(weights.columns)

    # 1. Drop inactive positions from gross/net accounting; sum for normalization.
    active = weights.abs() > 0
    n_active = active.sum(axis=1)

    # 2. Apply max_positions filter.
    if config.max_positions is not None:
        # For each row, zero out all but the top-|signal| active positions.
        ranked = weights.abs().rank(axis=1, ascending=False, method="first")
        weights = weights.where(ranked <= config.max_positions, 0.0)
        active = weights.abs() > 0
        n_active = active.sum(axis=1)

    # 3. Apply sizing transform.
    if config.position_sizing == "vol_target":
        # Inverse-vol scaling per ticker.
        vol = pd.DataFrame(index=weights.index, columns=tickers, dtype=float)
        for t in tickers:
            vol[t] = _realized_vol(prices[t]["close"].reindex(weights.index))
        inv_vol = 1.0 / vol.replace(0, np.nan)
        weights = weights * inv_vol
        weights = weights.fillna(0.0)
    elif config.position_sizing == "fixed_fractional":
        weights = weights.where(weights.abs() <= config.fixed_fraction, np.sign(weights) * config.fixed_fraction)

    # Skip gross/net normalization when fixed_fractional caps were applied — the
    # cap defines the absolute maximum per position and must not be violated.
    if config.position_sizing == "fixed_fractional":
        return weights

    # 4. Normalize to target_net and target_gross.
    # Net exposure = sum(weights). Gross = sum(|w|).
    net = weights.sum(axis=1)
    gross = weights.abs().sum(axis=1)

    # Normalize net to target_net_exposure.
    scale_net = np.where(net.abs() > 0, config.target_net_exposure / net.abs(), 1.0)
    weights = weights.mul(scale_net, axis=0)

    # Normalize gross to target_gross_exposure.
    gross = weights.abs().sum(axis=1)
    scale_gross = np.where(gross > 0, config.target_gross_exposure / gross, 1.0)
    weights = weights.mul(scale_gross, axis=0)

    return weights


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
    period = "W" if cadence == "weekly" else "M"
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