"""Domain exceptions."""
from __future__ import annotations


class BacktesterError(Exception):
    """Base class for all framework errors."""


class InsufficientDataError(BacktesterError):
    """Raised when no usable data can be loaded for any requested ticker."""


class StrategyError(BacktesterError):
    """Raised when a strategy produces invalid signals."""


class ConfigError(BacktesterError):
    """Raised when configuration is invalid (e.g. negative commission)."""


class DataDownloadError(BacktesterError):
    """Raised when yfinance download fails after retries."""
