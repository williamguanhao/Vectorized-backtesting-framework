"""Buy-and-hold long-only strategy."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class BuyAndHold(Strategy):
    name = "buy_and_hold"

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        return {
            ticker: pd.Series(1, index=df.index, dtype=int)
            for ticker, df in prices.items()
        }
