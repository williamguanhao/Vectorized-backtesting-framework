"""Simple moving average crossover strategy."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class SMACross(Strategy):
    name = "sma_cross"

    def __init__(self, fast: int = 20, slow: int = 50) -> None:
        super().__init__(fast=fast, slow=slow)
        if fast >= slow:
            raise ValueError("fast must be < slow")
        self.fast = fast
        self.slow = slow

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            f = close.rolling(self.fast).mean()
            s = close.rolling(self.slow).mean()
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[f > s] = 1
            sig[f < s] = -1
            out[ticker] = sig
        return out
