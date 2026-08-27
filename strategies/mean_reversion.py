"""Bollinger band mean reversion strategy."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class MeanReversionBollinger(Strategy):
    name = "mean_reversion_bollinger"

    def __init__(self, window: int = 20, num_std: float = 2.0) -> None:
        super().__init__(window=window, num_std=num_std)
        self.window = window
        self.num_std = num_std

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            sma = close.rolling(self.window).mean()
            std = close.rolling(self.window).std()
            upper = sma + self.num_std * std
            lower = sma - self.num_std * std
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[close < lower] = 1   # oversold -> long
            sig[close > upper] = -1  # overbought -> short
            out[ticker] = sig
        return out
