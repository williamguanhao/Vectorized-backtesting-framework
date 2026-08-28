"""Quick data-fetch helper.

Import and call:
    from scripts.fetch_data import fetch
    prices = fetch(["AAPL", "MSFT", "GOOG"], start="2020-01-01", end="2024-12-31")

Or run from the shell:
    python -m scripts.fetch_data AAPL,MSFT,GOOG --start 2020-01-01 --end 2024-12-31

The first call downloads and caches to ./data/{ticker}.parquet; subsequent calls
read from cache unless you pass refresh=True.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

# Make the package importable when this file is run directly via `python scripts/fetch_data.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backtester.data import load as _load  # noqa: E402


def fetch(
    tickers: Sequence[str] | str,
    start: str = "2010-01-01",
    end: str | None = None,
    cache_dir: str | Path = "./data",
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download (or load from cache) OHLCV data for the given tickers.

    Parameters
    ----------
    tickers : str or sequence of str
        Comma-separated string ("AAPL,MSFT") or a list (["AAPL","MSFT"]).
    start, end : str
        ISO date strings. `end` defaults to today.
    cache_dir : str or Path
        Where parquet files live. Default "./data".
    refresh : bool
        Force re-download even if cache is fresh.

    Returns
    -------
    dict[str, pd.DataFrame]
        {ticker: DataFrame} with columns [open, high, low, close, volume],
        indexed by date.
    """
    if isinstance(tickers, str):
        ticker_list = [t.strip() for t in tickers.split(",") if t.strip()]
    else:
        ticker_list = list(tickers)
    if not ticker_list:
        raise ValueError("Provide at least one ticker")

    end_str = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    data = _load(ticker_list, start, end_str, refresh=refresh, cache_dir=cache_dir)

    print(f"Loaded {len(data)} ticker(s) into {cache_dir}:")
    for ticker, df in data.items():
        print(
            f"  {ticker:6s}  {len(df):>5d} bars  "
            f"{df.index.min().date()}  →  {df.index.max().date()}"
        )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch OHLCV data via yfinance with parquet cache")
    parser.add_argument("tickers", help="Comma-separated tickers, e.g. AAPL,MSFT,GOOG")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", default="./data")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    fetch(args.tickers, args.start, args.end, args.cache_dir, args.refresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())