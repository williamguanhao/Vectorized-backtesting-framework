"""Backtesting framework for stocks and ETFs using yfinance."""
from __future__ import annotations

from backtester.costs import CostConfig
from backtester.engine import BacktestResult, run
from backtester.metrics import MetricsReport, compute
from backtester.montecarlo import MonteCarloResult, simulate
from backtester.portfolio import PortfolioConfig
from backtester.risk import RiskConfig
from backtester.strategy import Strategy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BacktestResult",
    "CostConfig",
    "MetricsReport",
    "MonteCarloResult",
    "PortfolioConfig",
    "RiskConfig",
    "Strategy",
    "compute",
    "run",
    "simulate",
]
