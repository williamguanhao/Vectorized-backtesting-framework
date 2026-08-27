"""Cross-sectional momentum: long top-N by 12-1 momentum, short bottom-N."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class Momentum(Strategy):
    name = "momentum"

    def __init__(self, lookback: int = 252, skip: int = 21, top_n: int = 5) -> None:
        super().__init__(lookback=lookback, skip=skip, top_n=top_n)
        self.lookback = lookback
        self.skip = skip
        self.top_n = top_n

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        tickers = list(prices.keys())
        # Reference index is the union of all price indices.
        ref_index = prices[tickers[0]].index
        for t in tickers[1:]:
            ref_index = ref_index.intersection(prices[t].index)
        # Momentum score per ticker: return over [t-skip, t-lookback] window.
        scores = pd.DataFrame(index=ref_index, columns=tickers, dtype=float)
        for t in tickers:
            close = prices[t]["close"].reindex(ref_index)
            scores[t] = (close.shift(self.skip) / close.shift(self.lookback)) - 1.0

        # Rank each day; top_n -> +1, bottom_n -> -1, rest -> 0.
        ranks = scores.rank(axis=1, ascending=False, na_option="bottom")
        n = len(tickers)
        out: dict[str, pd.Series] = {}
        for t in tickers:
            sig = pd.Series(0, index=ref_index, dtype=int)
            sig[ranks[t] <= self.top_n] = 1
            sig[ranks[t] > n - self.top_n] = -1
            out[t] = sig
        return out
