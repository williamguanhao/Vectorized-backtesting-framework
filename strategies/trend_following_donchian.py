"""Donchian-breakout trend-following strategy.

Enters long when close breaks above the prior N-bar high; enters short (when
``long_only=False``) when close breaks below the prior N-bar low. Signals are
persistent — the strategy holds +1 (or -1) every bar it is in a position, only
flipping back to flat when price breaks the opposite-side level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.strategy import Strategy


class TrendFollowingDonchian(Strategy):
    name = "trend_following_donchian"

    def __init__(self, lookback: int = 50, long_only: bool = True) -> None:
        super().__init__(lookback=lookback, long_only=long_only)
        self.lookback = lookback
        self.long_only = long_only

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            high = df["high"]
            low = df["low"]
            close = df["close"]

            upper = high.rolling(self.lookback).max().shift(1)
            lower = low.rolling(self.lookback).min().shift(1)

            state = 0
            sig = np.zeros(len(df), dtype=int)
            ci = close.to_numpy()
            ui = upper.to_numpy()
            li = lower.to_numpy()

            for i in range(len(df)):
                ux, lx = ui[i], li[i]
                if np.isnan(ux):  # warmup
                    continue
                c = ci[i]
                if self.long_only:
                    if state == 0 and c > ux:
                        state = 1
                        sig[i] = 1
                    elif state == 1 and c < lx:
                        state = 0
                    elif state == 1:
                        sig[i] = 1
                else:
                    if state == 0:
                        if c > ux:
                            state = 1
                            sig[i] = 1
                        elif c < lx:
                            state = -1
                            sig[i] = -1
                    elif state == 1:
                        if c < lx:
                            state = 0
                        else:
                            sig[i] = 1
                    elif state == -1:
                        if c > ux:
                            state = 0
                        else:
                            sig[i] = -1

            out[ticker] = pd.Series(sig, index=df.index, dtype=int)
        return out
