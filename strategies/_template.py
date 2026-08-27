"""Template strategy — copy this file and implement generate_signals."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class MyStrategy(Strategy):
    """Replace this docstring and the class name with your own."""

    name = "my_strategy"

    def __init__(self, lookback: int = 20) -> None:
        super().__init__(lookback=lookback)
        self.lookback = lookback

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            sma = close.rolling(self.lookback).mean()
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[close > sma] = 1
            sig[close < sma] = -1
            out[ticker] = sig
        return out