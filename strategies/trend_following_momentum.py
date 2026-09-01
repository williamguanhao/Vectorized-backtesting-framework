"""Time-series momentum (sign of trailing return) trend-following strategy.

Goes long when the trailing ``lookback``-bar return (skipping the most recent
``skip`` bars to avoid microstructure-driven mean reversion) is positive;
optional short side when ``long_only=False``. Signal re-evaluates each bar from
the rolling return — no explicit state machine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.strategy import Strategy


class TrendFollowingMomentum(Strategy):
    name = "trend_following_momentum"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        long_only: bool = True,
    ) -> None:
        super().__init__(lookback=lookback, skip=skip, long_only=long_only)
        self.lookback = lookback
        self.skip = skip
        self.long_only = long_only

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            ret = (
                close.shift(self.skip) / close.shift(self.skip + self.lookback)
                - 1.0
            )
            sig = (
                (ret > 0).astype(int)
                if self.long_only
                else np.sign(ret).fillna(0).astype(int)
            )
            out[ticker] = sig
        return out
