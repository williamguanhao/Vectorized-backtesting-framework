"""RSI-2 mean reversion (Connors-style)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.strategy import Strategy


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    # Avoid `loss.replace(0, pd.NA)` (which forces object dtype and triggers
    # a fillna downcasting FutureWarning). Use np.nan instead and clip the
    # resulting RS to keep the result a clean float64 Series.
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(loss > 0, gain / loss, np.nan)
    rsi = pd.Series(100 - (100 / (1 + rs)), index=close.index)
    return rsi.fillna(50.0)


class RSI2(Strategy):
    name = "rsi_2"

    def __init__(self, rsi_window: int = 2, oversold: int = 10, overbought: int = 90) -> None:
        super().__init__(rsi_window=rsi_window, oversold=oversold, overbought=overbought)
        self.rsi_window = rsi_window
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            rsi = _rsi(df["close"], self.rsi_window)
            sig = pd.Series(0, index=df.index, dtype=int)
            sig[rsi < self.oversold] = 1
            sig[rsi > self.overbought] = -1
            out[ticker] = sig
        return out
