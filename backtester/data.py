"""Data loading: yfinance download with parquet cache."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Union

import pandas as pd
import yfinance

from backtester.exceptions import DataDownloadError, InsufficientDataError

logger = logging.getLogger(__name__)

DateLike = Union[str, pd.Timestamp]


def _parquet_path(ticker: str, cache_dir: Path | str) -> Path:
    return Path(cache_dir) / f"{ticker}.parquet"


def _is_stale(path: Path, today: pd.Timestamp) -> bool:
    if not path.exists():
        return True
    df = pd.read_parquet(path)
    if df.empty:
        return True
    last = pd.Timestamp(df.index.max())
    # Stale if last bar is older than yesterday (we want at least up to T-1).
    return last.normalize() < (today.normalize() - pd.Timedelta(days=1))


def _yfinance_download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Raw yfinance call — wrapped to allow mocking in tests."""
    raw = yfinance.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        return raw
    # Flat column index from yfinance becomes a regular index.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    # Normalize column names to lowercase for consistency.
    raw.columns = [str(c).lower() for c in raw.columns]
    raw = raw.rename(columns={"adj close": "close"})
    cols = [c for c in ["open", "high", "low", "close", "volume"] if c in raw.columns]
    return raw[cols].sort_index()


def _download_with_retry(ticker: str, start: str, end: str) -> pd.DataFrame:
    """One retry with exponential backoff; raises DataDownloadError on persistent failure."""
    delays = [0.0, 0.5, 2.0]
    last_err: Exception | None = None
    for delay in delays:
        if delay:
            time.sleep(delay)
        try:
            return _yfinance_download(ticker, start, end)
        except Exception as e:  # network, rate limit, etc.
            last_err = e
            logger.warning("download %s failed: %s; retrying", ticker, e)
    raise DataDownloadError(f"Failed to download {ticker}: {last_err}")


def load(
    tickers: list[str],
    start: DateLike,
    end: DateLike,
    refresh: bool = False,
    cache_dir: str | Path = "./data",
    today: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV data for tickers, using parquet cache; download if missing or stale."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if today is None:
        today = pd.Timestamp.today().normalize()

    start_str = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(end).strftime("%Y-%m-%d")

    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = _parquet_path(ticker, cache_dir)
        if refresh or _is_stale(path, today):
            try:
                df = _download_with_retry(ticker, start_str, end_str)
                if df.empty:
                    logger.warning("No data returned for %s", ticker)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(path)
                out[ticker] = df
            except Exception as e:
                logger.warning("Skipping %s due to download failure: %s", ticker, e)
                continue
        else:
            out[ticker] = pd.read_parquet(path)
    if not out:
        raise InsufficientDataError(
            f"No data could be loaded for any of {tickers}"
        )
    return out