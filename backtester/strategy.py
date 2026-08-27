"""Strategy base class and signal contract."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from backtester.exceptions import StrategyError

VALID_SIGNAL_VALUES: frozenset[int] = frozenset({-1, 0, 1})


class Strategy(ABC):
    """Base class for trading strategies.

    Subclasses implement `generate_signals`. Signals are interpreted as desired
    position state at the next bar's open: +1 = long, -1 = short, 0 = flat.
    """

    name: str = "Strategy"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        """Return {ticker -> Series of values in {-1, 0, +1}} aligned to prices."""
        raise NotImplementedError

    def on_start(self, prices: dict[str, pd.DataFrame]) -> None:
        """Hook: called once before the engine runs. Default no-op."""

    def on_bar(self, date: pd.Timestamp, prices: dict[str, pd.DataFrame]) -> None:
        """Hook: called per bar. Default no-op."""


def validate_signals(
    signals: dict[str, pd.Series], prices: dict[str, pd.DataFrame]
) -> None:
    """Validate signal contract: values in {-1, 0, 1}, all tickers present, indices align."""
    missing = set(prices) - set(signals)
    if missing:
        raise StrategyError(f"signals missing for tickers: {sorted(missing)}")
    extra = set(signals) - set(prices)
    if extra:
        raise StrategyError(f"signals include unknown tickers: {sorted(extra)}")
    for ticker, sig in signals.items():
        if not isinstance(sig, pd.Series):
            raise StrategyError(f"signal for {ticker} is not a Series")
        bad = sorted(set(sig.unique().tolist()) - VALID_SIGNAL_VALUES)
        if bad:
            raise StrategyError(
                f"invalid signal values for {ticker}: {bad} "
                f"(must be subset of {{-1, 0, +1}})"
            )
        if not sig.index.equals(prices[ticker].index):
            raise StrategyError(
                f"signal index for {ticker} does not match prices index"
            )