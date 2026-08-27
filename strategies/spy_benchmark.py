"""SPY-only benchmark signal — returns 0 for non-SPY tickers."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class SPYBenchmark(Strategy):
    name = "spy_benchmark"

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        return {
            ticker: pd.Series(1 if ticker.upper() == "SPY" else 0, index=df.index, dtype=int)
            for ticker, df in prices.items()
        }
