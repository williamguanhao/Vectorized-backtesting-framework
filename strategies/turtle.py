"""Turtle Trading System — canonical System 1 (20/10) and System 2 (55/20).

The original Turtles (Richard Dennis, 1980s) used *separate* lookbacks for entry
and exit: a position is opened on a long breakout of an N-bar high and closed
on a drop below an M-bar low, with M < N. System 1 uses N=20 / M=10; System 2
uses N=55 / M=20. This strategy implements the breakout-only core of those rules
in long-only form (the original was equity long-only and commodity futures long
with pyramiding — out of scope here).

Signals are persistent: the strategy holds +1 every bar it's in a long position,
only flipping back to flat when the close breaks below the M-bar low.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from backtester.strategy import Strategy

System = Literal["S1", "S2"]


class Turtle(Strategy):
    name = "turtle"

    def __init__(
        self,
        system: System = "S1",
        long_only: bool = True,
    ) -> None:
        super().__init__(system=system, long_only=long_only)
        self.system = system
        self.long_only = long_only
        if system == "S1":
            self.entry_lookback = 20
            self.exit_lookback = 10
        elif system == "S2":
            self.entry_lookback = 55
            self.exit_lookback = 20
        else:
            raise ValueError(f"system must be 'S1' or 'S2', got {system!r}")

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            high = df["high"]
            low = df["low"]
            close = df["close"]

            upper_entry = high.rolling(self.entry_lookback).max().shift(1)
            lower_exit = low.rolling(self.exit_lookback).min().shift(1)

            if self.long_only:
                state = 0  # 0 = flat, 1 = long
                sig = np.zeros(len(df), dtype=int)
                ci = close.to_numpy()
                ue = upper_entry.to_numpy()
                le = lower_exit.to_numpy()
                for i in range(len(df)):
                    ux, lx = ue[i], le[i]
                    if np.isnan(ux) or np.isnan(lx):
                        continue
                    c = ci[i]
                    if state == 0 and c > ux:
                        state = 1
                        sig[i] = 1
                    elif state == 1 and c < lx:
                        state = 0
                    elif state == 1:
                        sig[i] = 1
            else:
                lower_entry = low.rolling(self.entry_lookback).min().shift(1)
                upper_exit = high.rolling(self.exit_lookback).max().shift(1)
                state = 0  # 0 = flat, +1 = long, -1 = short
                sig = np.zeros(len(df), dtype=int)
                ci = close.to_numpy()
                uel = upper_entry.to_numpy()
                lel = lower_entry.to_numpy()
                uxe = upper_exit.to_numpy()
                lxe = lower_exit.to_numpy()
                for i in range(len(df)):
                    if (
                        np.isnan(uel[i])
                        or np.isnan(lel[i])
                        or np.isnan(uxe[i])
                        or np.isnan(lxe[i])
                    ):
                        continue
                    c = ci[i]
                    if state == 0:
                        if c > uel[i]:
                            state = 1
                            sig[i] = 1
                        elif c < lel[i]:
                            state = -1
                            sig[i] = -1
                    elif (state == 1 and c < lxe[i]) or (
                        state == -1 and c > uxe[i]
                    ):
                        state = 0
                    else:
                        if state == 1:
                            sig[i] = 1
                        elif state == -1:
                            sig[i] = -1

            out[ticker] = pd.Series(sig, index=df.index, dtype=int)
        return out
