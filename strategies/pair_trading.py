"""Z-score of price ratio pair trading strategy.

Trades a hardcoded pair of tickers: when A/B price ratio deviates from its
rolling mean by `entry_z` standard deviations, the strategy enters a paired
long/short position (long A / short B if ratio is unusually low, or short A /
long B if unusually high). Exits when the z-score reverts to within
`exit_z` of zero.

Signals are persistent: the strategy holds the same +1/-1 pair for every bar
it is in a position, only flipping back to flat on exit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.exceptions import StrategyError
from backtester.strategy import Strategy


class PairTradingZScore(Strategy):
    name = "pair_trading_zscore"

    def __init__(
        self,
        ticker_a: str | None = None,
        ticker_b: str | None = None,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
    ) -> None:
        super().__init__(
            ticker_a=ticker_a,
            ticker_b=ticker_b,
            lookback=lookback,
            entry_z=entry_z,
            exit_z=exit_z,
        )
        self._ticker_a = ticker_a
        self._ticker_b = ticker_b
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    @property
    def ticker_a(self) -> str:
        return self._ticker_a  # type: ignore[return-value]

    @property
    def ticker_b(self) -> str:
        return self._ticker_b  # type: ignore[return-value]

    def _resolve_pair(self, prices: dict[str, pd.DataFrame]) -> tuple[str, str]:
        """Return the (ticker_a, ticker_b) pair, auto-deriving from prices if needed."""
        # When the CLI runs with no --strategy-params, both are None and we pick
        # the first two tickers in insertion order (which is the order the data
        # loader processes --tickers). When --strategy-params is used, the explicit
        # values win; any still-None side falls back to a same-list slot.
        available = list(prices.keys())
        if len(available) < 2:
            raise StrategyError(
                f"pair trading requires at least 2 tickers in prices, got {len(available)}"
            )
        a = self._ticker_a if self._ticker_a is not None else available[0]
        b_candidates = [t for t in available if t != a]
        b = self._ticker_b if self._ticker_b is not None else b_candidates[0]
        if a == b:
            raise StrategyError(
                f"ticker_a and ticker_b must differ (got {a!r})"
            )
        if a not in prices or b not in prices:
            missing = sorted({a, b} - set(prices))
            raise StrategyError(f"pair tickers missing from prices: {missing}")
        return a, b

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        ticker_a, ticker_b = self._resolve_pair(prices)

        a_close = prices[ticker_a]["close"]
        b_close = prices[ticker_b]["close"]

        common = a_close.index.intersection(b_close.index)
        ratio = a_close.reindex(common) / b_close.reindex(common)
        mean = ratio.rolling(self.lookback).mean()
        std = ratio.rolling(self.lookback).std()
        z = (ratio - mean) / std

        # State machine: 0=flat, +1=long pair (A+,B-), -1=short pair (A-,B+).
        state = 0
        sig_a = np.zeros(len(common), dtype=int)
        sig_b = np.zeros(len(common), dtype=int)

        z_values = z.to_numpy()
        for i in range(len(common)):
            zi = z_values[i]
            if np.isnan(zi):
                continue
            if state == 0:
                if zi <= -self.entry_z:
                    state = 1
                    sig_a[i], sig_b[i] = 1, -1
                elif zi >= self.entry_z:
                    state = -1
                    sig_a[i], sig_b[i] = -1, 1
            elif (state == 1 and zi >= -self.exit_z) or (
                state == -1 and zi <= self.exit_z
            ):
                state = 0
            else:
                # Persist current state's signals across bars while in a position.
                if state == 1:
                    sig_a[i], sig_b[i] = 1, -1
                elif state == -1:
                    sig_a[i], sig_b[i] = -1, 1

        sig_a_series = pd.Series(sig_a, index=common, dtype=int)
        sig_b_series = pd.Series(sig_b, index=common, dtype=int)

        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            if ticker == ticker_a:
                out[ticker] = sig_a_series.reindex(df.index, fill_value=0)
            elif ticker == ticker_b:
                out[ticker] = sig_b_series.reindex(df.index, fill_value=0)
            else:
                out[ticker] = pd.Series(0, index=df.index, dtype=int)
        return out
