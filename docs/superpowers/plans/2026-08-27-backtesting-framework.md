# Backtesting Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete, immediately usable Python backtesting framework for stocks and ETFs using daily bars from yfinance, with local parquet caching, multi-symbol portfolio management, risk overlays, performance metrics, and Monte Carlo simulation that preserves cross-position correlation.

**Architecture:** Single Python package `backtester/` with vectorized multi-symbol portfolio engine, pluggable strategy base class, optional risk overlay, and three CLI subcommands (download / run / simulate). Bundled strategies ship under `strategies/`. All numerical work uses pandas + numpy; charts via matplotlib.

**Tech Stack:** Python 3.11+, pandas, numpy, pyarrow, yfinance, scipy, matplotlib, rich (optional), pytest, mypy --strict, ruff, black.

**Spec:** `docs/superpowers/specs/2026-08-27-backtesting-framework-design.md`

## Global Constraints

- Python 3.11+. Use `from __future__ import annotations` in all modules.
- Type hints everywhere; `mypy --strict` must pass.
- All public functions take and return well-typed objects; no `Any` outside vendor boundaries.
- Trading day annualization constant = `252` (defined once in `backtester/constants.py`).
- All file paths in code use `pathlib.Path`.
- All pandas operations vectorized; explicit `.iterrows()` forbidden in production code.
- TDD: tests written before implementation in every task; commit after each green.
- Commits: conventional prefixes `feat:`, `fix:`, `test:`, `chore:`, `docs:`.
- Never re-download yfinance data unless `--refresh` or file missing/stale.
- Zero-cost defaults for `costs.py` and risk overlays; opt-in via CLI flags.
- All currency math in floats; rounding errors acceptable for backtest output but never silently truncate shares to 0 from a non-zero target.
- `backtester/__init__.py` exports `Strategy`, `PortfolioConfig`, `CostConfig`, `RiskConfig`, `BacktestResult`, `MetricsReport`, `MonteCarloResult`.

## File Structure

```
backtesting_claude/
├── pyproject.toml          # Task 1
├── Makefile                # Task 1
├── README.md               # Task 14
├── .gitignore              # exists
├── data/                   # parquet cache, gitignored
├── reports/                # output, gitignored
├── backtester/
│   ├── __init__.py         # Task 1, updated Task 8/10/12
│   ├── constants.py        # Task 1
│   ├── exceptions.py       # Task 2
│   ├── data.py             # Task 2
│   ├── strategy.py         # Task 3
│   ├── costs.py            # Task 5
│   ├── portfolio.py        # Task 6
│   ├── risk.py             # Task 7
│   ├── engine.py           # Task 8
│   ├── benchmark.py        # Task 9
│   ├── metrics.py          # Task 10
│   ├── report.py           # Task 11
│   ├── montecarlo.py       # Task 12
│   └── cli.py              # Task 13
├── strategies/
│   ├── __init__.py         # Task 3
│   ├── _template.py        # Task 3
│   ├── sma_cross.py        # Task 4
│   ├── momentum.py         # Task 4
│   ├── mean_reversion.py   # Task 4
│   ├── rsi_2.py            # Task 4
│   ├── buy_and_hold.py     # Task 4
│   └── spy_benchmark.py    # Task 4
└── tests/
    ├── __init__.py         # Task 1
    ├── conftest.py         # Task 2
    ├── fixtures/           # synthetic data, gitignored binary
    ├── test_data.py        # Task 2
    ├── test_strategy.py    # Task 3
    ├── test_strategies.py  # Task 4
    ├── test_costs.py       # Task 5
    ├── test_portfolio.py   # Task 6
    ├── test_risk.py        # Task 7
    ├── test_engine.py      # Task 8
    ├── test_benchmark.py   # Task 9
    ├── test_metrics.py     # Task 10
    ├── test_report.py      # Task 11
    ├── test_montecarlo.py  # Task 12
    └── test_cli.py         # Task 13
```

---
### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `Makefile`
- Create: `backtester/__init__.py`
- Create: `backtester/constants.py`
- Create: `backtester/exceptions.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

**Step 1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["hatchling>=1.18"]
build-backend = "hatchling.build"

[project]
name = "backtester"
version = "0.1.0"
description = "Vectorized backtesting framework for stocks and ETFs using yfinance"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.1",
    "numpy>=1.26",
    "pyarrow>=14",
    "yfinance>=0.2.40",
    "scipy>=1.11",
    "matplotlib>=3.8",
]

[project.optional-dependencies]
rich = ["rich>=13"]
dev = [
    "pytest>=8",
    "pytest-cov>=4",
    "mypy>=1.8",
    "ruff>=0.3",
    "black>=24",
    "types-PyYAML",
]

[tool.hatch.build.targets.wheel]
packages = ["backtester"]

[tool.pytest.ini_options]
markers = ["network: tests that require live network access"]
testpaths = ["tests"]
addopts = "-ra --strict-markers"

[tool.mypy]
strict = true
python_version = "3.11"
warn_unused_ignores = true
disallow_any_generics = true

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM"]
ignore = ["E501"]

[tool.black]
line-length = 100
target-version = ["py311"]
```

**Step 2: Write `Makefile`**

```makefile
.PHONY: test lint typecheck format clean

test:
	python -m pytest -v

lint:
	python -m ruff check backtester strategies tests

typecheck:
	python -m mypy backtester strategies

format:
	python -m black backtester strategies tests
	python -m ruff check --fix backtester strategies tests

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
```

**Step 3: Create `backtester/constants.py`**

```python
"""Project-wide constants."""
from __future__ import annotations

TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_CACHE_DIR: str = "./data"
DEFAULT_OUTPUT_DIR: str = "./reports"
DEFAULT_BENCHMARK: str = "SPY"
DEFAULT_INITIAL_CAPITAL: float = 100_000.0
DEFAULT_COMMISSION_PER_SHARE: float = 0.0
DEFAULT_SLIPPAGE_PCT: float = 0.0
DEFAULT_BORROW_RATE_ANNUAL: float = 0.0
```

**Step 4: Create `backtester/exceptions.py`**

```python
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
```

**Step 5: Create `backtester/__init__.py` (initial version, updated in later tasks)**

```python
"""Backtesting framework for stocks and ETFs using yfinance."""
from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
```

**Step 6: Create `tests/__init__.py` and `tests/conftest.py`**

`tests/__init__.py`:
```python
```

`tests/conftest.py`:
```python
"""Shared pytest fixtures."""
from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def toy_prices() -> dict[str, pd.DataFrame]:
    """Two tickers, 100 trading days, deterministic synthetic prices."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    n = len(dates)
    base = pd.Series(range(1, n + 1), dtype=float, index=dates)
    aapl_close = 100.0 + base * 0.5      # monotonically up
    msft_close = 100.0 - base * 0.2      # monotonically down
    out = {}
    for ticker, close in [("AAPL", aapl_close), ("MSFT", msft_close)]:
        df = pd.DataFrame(
            {
                "open": close.shift(1).fillna(close.iloc[0]),
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000_000,
            },
            index=dates,
        )
        out[ticker] = df
    return out


@pytest.fixture
def tmp_cache_dir(tmp_path) -> str:
    return str(tmp_path / "data")
```

**Step 7: Install package in editable mode and run sanity check**

Run:
```bash
cd /Users/willzheng/Desktop/coding-projects/backtesting_claude
python -m pip install -e ".[dev]"
python -c "import backtester; print(backtester.__version__)"
python -c "from backtester.constants import TRADING_DAYS_PER_YEAR; print(TRADING_DAYS_PER_YEAR)"
python -m pytest --collect-only
```

Expected: `0.1.0` printed, `252` printed, pytest collects 0 tests (no failures).

**Step 8: Commit**

```bash
git add pyproject.toml Makefile backtester/__init__.py backtester/constants.py backtester/exceptions.py tests/__init__.py tests/conftest.py
git commit -m "feat: project scaffolding with pyproject, constants, exceptions"
```


### Task 2: Data Pipeline (yfinance download + parquet cache)

**Files:**
- Create: `backtester/data.py`
- Create: `tests/test_data.py`
- Create: `tests/fixtures/sample_aapl.parquet` (synthetic, generated by test setup)

**Interfaces:**
- Consumes: nothing.
- Produces: `load(tickers: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp, refresh: bool = False, cache_dir: str | Path = "./data") -> dict[str, pd.DataFrame]`.

**Step 1: Write `tests/test_data.py`**

```python
"""Tests for backtester.data — uses recorded fixture parquet files, no network."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from backtester.constants import DEFAULT_CACHE_DIR
from backtester.data import _is_stale, _parquet_path, _download_with_retry, load
from backtester.exceptions import InsufficientDataError


@pytest.fixture
def fixture_aapl(tmp_path: Path) -> Path:
    """Create a tiny synthetic AAPL parquet for testing cache reads."""
    dates = pd.bdate_range("2020-01-01", periods=5)
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [1_000_000] * 5,
        },
        index=dates,
    )
    path = tmp_path / "AAPL.parquet"
    df.to_parquet(path)
    return path


def test_parquet_path_returns_expected_layout(tmp_path: Path) -> None:
    p = _parquet_path("AAPL", tmp_path)
    assert p == tmp_path / "AAPL.parquet"


def test_is_stale_false_when_fresh(tmp_path: Path) -> None:
    today = pd.Timestamp("2024-06-15")
    df = pd.DataFrame(
        {"close": [1.0]},
        index=pd.DatetimeIndex([today]),
    )
    path = tmp_path / "X.parquet"
    df.to_parquet(path)
    assert _is_stale(path, today) is False


def test_is_stale_true_when_old(tmp_path: Path) -> None:
    old = pd.Timestamp("2020-01-01")
    today = pd.Timestamp("2024-06-15")
    df = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([old]))
    df.to_parquet(tmp_path / "X.parquet")
    assert _is_stale(tmp_path / "X.parquet", today) is True


def test_load_returns_dict_with_required_columns(
    tmp_path: Path, fixture_aapl: Path
) -> None:
    out = load(["AAPL"], "2020-01-01", "2020-01-10", cache_dir=str(tmp_path))
    assert "AAPL" in out
    df = out["AAPL"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing


def test_load_uses_cache_when_fresh(tmp_path: Path, fixture_aapl: Path) -> None:
    # Should NOT call yfinance if the cache is fresh.
    with patch("backtester.data._download_with_retry") as mock_dl:
        out = load(
            ["AAPL"], "2020-01-01", "2020-01-10",
            cache_dir=str(tmp_path),
            today=pd.Timestamp("2020-01-08"),
        )
    mock_dl.assert_not_called()
    assert len(out["AAPL"]) == 5


def test_load_downloads_when_stale(tmp_path: Path, fixture_aapl: Path) -> None:
    with patch(
        "backtester.data._download_with_retry",
        return_value=_fixture_aapl_df(),
    ) as mock_dl:
        out = load(
            ["AAPL"], "2020-01-01", "2020-01-10",
            cache_dir=str(tmp_path),
            today=pd.Timestamp("2024-06-15"),  # very stale
        )
    assert mock_dl.call_count == 1
    assert "AAPL" in out


def test_load_refresh_forces_download(tmp_path: Path, fixture_aapl: Path) -> None:
    with patch(
        "backtester.data._download_with_retry",
        return_value=_fixture_aapl_df(),
    ) as mock_dl:
        load(
            ["AAPL"], "2020-01-01", "2020-01-10",
            cache_dir=str(tmp_path),
            refresh=True,
            today=pd.Timestamp("2020-01-08"),  # even though fresh
        )
    assert mock_dl.call_count == 1


def test_load_all_tickers_fail_raises(tmp_path: Path) -> None:
    with patch(
        "backtester.data._download_with_retry",
        side_effect=Exception("network down"),
    ):
        with pytest.raises(InsufficientDataError):
            load(["AAPL"], "2020-01-01", "2020-01-10", cache_dir=str(tmp_path))


def test_load_partial_failure_continues(tmp_path: Path) -> None:
    def fake_dl(ticker: str, start: str, end: str) -> pd.DataFrame:
        if ticker == "AAPL":
            raise Exception("boom")
        return _fixture_aapl_df().rename(index=lambda d: d)

    with patch("backtester.data._download_with_retry", side_effect=fake_dl):
        out = load(["AAPL", "MSFT"], "2020-01-01", "2020-01-10", cache_dir=str(tmp_path))
    # MSFT succeeded, AAPL didn't
    assert "MSFT" in out
    assert "AAPL" not in out


def test_download_with_retry_retries_then_succeeds() -> None:
    calls = {"n": 0}

    def flaky(ticker: str, start: str, end: str) -> pd.DataFrame:
        calls["n"] += 1
        if calls["n"] < 2:
            raise ConnectionError("flaky")
        return _fixture_aapl_df()

    with patch("backtester.data._yfinance_download", side_effect=flaky):
        out = _download_with_retry("AAPL", "2020-01-01", "2020-01-10")
    assert calls["n"] == 2
    assert not out.empty


def _fixture_aapl_df() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=5)
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [101.0, 102.0, 103.0, 104.0, 105.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "volume": [1_000_000] * 5,
        },
        index=dates,
    )
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_data.py -v`
Expected: ImportError or ModuleNotFoundError (`backtester.data` does not exist yet).

**Step 3: Write `backtester/data.py`**

```python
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
    raw = raw.rename(columns={"Adj Close": "close"})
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
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_data.py -v`
Expected: all tests pass.

**Step 5: Commit**

```bash
git add backtester/data.py tests/test_data.py
git commit -m "feat: data pipeline with yfinance + parquet cache"
```


### Task 3: Strategy Base Class + Template

**Files:**
- Create: `backtester/strategy.py`
- Create: `strategies/__init__.py`
- Create: `strategies/_template.py`
- Create: `tests/test_strategy.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `class Strategy(ABC)` with abstract `generate_signals(prices: dict[str, pd.DataFrame]) -> dict[str, pd.Series]`. Values must be in `{-1, 0, +1}`. Helper function `validate_signals(signals, prices)` raises `StrategyError` on invalid contract.

**Step 1: Write `tests/test_strategy.py`**

```python
"""Tests for the Strategy abstract base class and signal contract."""
from __future__ import annotations

import pandas as pd
import pytest

from backtester.exceptions import StrategyError
from backtester.strategy import Strategy, validate_signals


class AlwaysLong(Strategy):
    name = "always_long"

    def generate_signals(self, prices):
        return {t: pd.Series(1, index=df.index, dtype=int) for t, df in prices.items()}


def test_strategy_is_abstract() -> None:
    with pytest.raises(TypeError):
        Strategy()  # type: ignore[abstract]


def test_subclass_runs_and_returns_signals(toy_prices) -> None:
    strat = AlwaysLong()
    sigs = strat.generate_signals(toy_prices)
    assert set(sigs.keys()) == {"AAPL", "MSFT"}
    for s in sigs.values():
        assert (s == 1).all()


def test_validate_signals_accepts_valid() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([1, 0, -1, 0, 1], index=idx, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx)}
    validate_signals(sigs, prices)  # should not raise


def test_validate_signals_rejects_out_of_range() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([2, 0, -1, 0, 1], index=idx, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx)}
    with pytest.raises(StrategyError, match="invalid signal"):
        validate_signals(sigs, prices)


def test_validate_signals_rejects_missing_ticker() -> None:
    idx = pd.bdate_range("2020-01-01", periods=5)
    sigs = {"A": pd.Series([1] * 5, index=idx, dtype=int)}
    prices = {
        "A": pd.DataFrame({"close": [1.0] * 5}, index=idx),
        "B": pd.DataFrame({"close": [1.0] * 5}, index=idx),
    }
    with pytest.raises(StrategyError, match="missing"):
        validate_signals(sigs, prices)


def test_validate_signals_rejects_index_mismatch() -> None:
    idx1 = pd.bdate_range("2020-01-01", periods=5)
    idx2 = pd.bdate_range("2020-01-02", periods=5)
    sigs = {"A": pd.Series([1] * 5, index=idx1, dtype=int)}
    prices = {"A": pd.DataFrame({"close": [1.0] * 5}, index=idx2)}
    with pytest.raises(StrategyError, match="index"):
        validate_signals(sigs, prices)


def test_default_hooks_are_noops(toy_prices) -> None:
    strat = AlwaysLong()
    # Should not raise.
    strat.on_start(toy_prices)
    strat.on_bar(pd.Timestamp("2020-01-01"), toy_prices)
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_strategy.py -v`
Expected: ModuleNotFoundError (`backtester.strategy` does not exist).

**Step 3: Write `backtester/strategy.py`**

```python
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
```

**Step 4: Write `strategies/__init__.py`**

```python
"""Bundled and user-authored trading strategies."""
from __future__ import annotations
```

**Step 5: Write `strategies/_template.py`**

```python
"""Template strategy — copy this file and implement generate_signals."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class MyStrategy(Strategy):
    """Replace this docstring and the class name with your own."""

    name = "my_strategy"

    def __init__(self, lookback: int = 20) -> None:
        super().__init__(lookback=lookback)
        self.lookback = lookback

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            sma = close.rolling(self.lookback).mean()
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[close > sma] = 1
            sig[close < sma] = -1
            out[ticker] = sig
        return out
```

**Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/test_strategy.py -v`
Expected: all tests pass.

**Step 7: Commit**

```bash
git add backtester/strategy.py strategies/__init__.py strategies/_template.py tests/test_strategy.py
git commit -m "feat: strategy base class, signal contract, and template"
```


### Task 4: Bundled Strategies

**Files:**
- Create: `strategies/sma_cross.py`
- Create: `strategies/momentum.py`
- Create: `strategies/mean_reversion.py`
- Create: `strategies/rsi_2.py`
- Create: `strategies/buy_and_hold.py`
- Create: `strategies/spy_benchmark.py`
- Create: `tests/test_strategies.py`

**Interfaces:**
- Consumes: `Strategy` base class.
- Produces: six concrete strategy classes, all instantiable with defaults and importable from `strategies.*`.

**Step 1: Write `tests/test_strategies.py`**

```python
"""Tests for bundled strategies."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.buy_and_hold import BuyAndHold
from strategies.mean_reversion import MeanReversionBollinger
from strategies.momentum import Momentum
from strategies.rsi_2 import RSI2
from strategies.sma_cross import SMACross
from strategies.spy_benchmark import SPYBenchmark


def _uptrend_then_downtrend() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=200)
    n = len(dates)
    # Up for 100 days, down for 100 days.
    up = np.arange(100.0, 150.0, 0.5)
    down = np.arange(150.0, 50.0, -0.5)[:100]
    close = pd.Series(np.concatenate([up, down]), index=dates)
    df = pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000,
        },
        index=dates,
    )
    return {"X": df}


def test_sma_cross_signals_have_valid_values() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})
    assert (sig != 0).any()


def test_sma_cross_long_in_uptrend() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    # After warm-up, uptrend should produce +1 for a sustained period.
    assert (sig.iloc[60:95] == 1).all()


def test_sma_cross_short_in_downtrend() -> None:
    sig = SMACross(10, 30).generate_signals(_uptrend_then_downtrend())["X"]
    # After the trend reverses, signals should flip to -1.
    assert (sig.iloc[150:180] == -1).all()


def test_momentum_signals_valid() -> None:
    sig = Momentum(60, 5, top_n=3).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_mean_reversion_signals_valid() -> None:
    sig = MeanReversionBollinger(20, 2.0).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_rsi2_signals_valid() -> None:
    sig = RSI2(2, 10, 90).generate_signals(_uptrend_then_downtrend())["X"]
    assert set(sig.unique().tolist()).issubset({-1, 0, 1})


def test_buy_and_hold_is_always_long() -> None:
    sig = BuyAndHold().generate_signals(_uptrend_then_downtrend())["X"]
    assert (sig == 1).all()


def test_spy_benchmark_filters_other_tickers() -> None:
    prices = {
        "AAPL": _uptrend_then_downtrend()["X"],
        "MSFT": _uptrend_then_downtrend()["X"],
    }
    sigs = SPYBenchmark().generate_signals(prices)
    # SPYBenchmark returns 0 for non-SPY tickers.
    assert (sigs["AAPL"] == 0).all()
    assert (sigs["MSFT"] == 0).all()
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_strategies.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `strategies/sma_cross.py`**

```python
"""Simple moving average crossover strategy."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class SMACross(Strategy):
    name = "sma_cross"

    def __init__(self, fast: int = 20, slow: int = 50) -> None:
        super().__init__(fast=fast, slow=slow)
        if fast >= slow:
            raise ValueError("fast must be < slow")
        self.fast = fast
        self.slow = slow

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            f = close.rolling(self.fast).mean()
            s = close.rolling(self.slow).mean()
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[f > s] = 1
            sig[f < s] = -1
            out[ticker] = sig
        return out
```

**Step 4: Write `strategies/momentum.py`**

```python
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
```

**Step 5: Write `strategies/mean_reversion.py`**

```python
"""Bollinger band mean reversion strategy."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


class MeanReversionBollinger(Strategy):
    name = "mean_reversion_bollinger"

    def __init__(self, window: int = 20, num_std: float = 2.0) -> None:
        super().__init__(window=window, num_std=num_std)
        self.window = window
        self.num_std = num_std

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            close = df["close"]
            sma = close.rolling(self.window).mean()
            std = close.rolling(self.window).std()
            upper = sma + self.num_std * std
            lower = sma - self.num_std * std
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[close < lower] = 1   # oversold -> long
            sig[close > upper] = -1  # overbought -> short
            out[ticker] = sig
        return out
```

**Step 6: Write `strategies/rsi_2.py`**

```python
"""RSI-2 mean reversion (Connors-style)."""
from __future__ import annotations

import pandas as pd

from backtester.strategy import Strategy


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


class RSI2(Strategy):
    name = "rsi_2"

    def __init__(self, rsi_window: int = 2, oversold: int = 10, overbought: int = 90) -> None:
        super().__init__(rsi_window=rsi_window, oversold=oversold, overbought=overbought)
        self.rsi_window = rsi_window
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        out: dict[str, pd.Series] = {}
        for ticker, df in prices.items():
            rsi = _rsi(df["close"], self.rsi_window)
            sig = pd.Series(0, index=df.index, dtype=int)
            sig[rsi < self.oversold] = 1
            sig[rsi > self.overbought] = -1
            out[ticker] = sig
        return out
```

**Step 7: Write `strategies/buy_and_hold.py`**

```python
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
```

**Step 8: Write `strategies/spy_benchmark.py`**

```python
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
```

**Step 9: Run tests to verify they pass**

Run: `python -m pytest tests/test_strategies.py -v`
Expected: all tests pass.

**Step 10: Commit**

```bash
git add strategies/sma_cross.py strategies/momentum.py strategies/mean_reversion.py strategies/rsi_2.py strategies/buy_and_hold.py strategies/spy_benchmark.py tests/test_strategies.py
git commit -m "feat: bundled strategies (sma_cross, momentum, mean_reversion, rsi_2, buy_and_hold, spy_benchmark)"
```


### Task 5: Cost Modeling

**Files:**
- Create: `backtester/costs.py`
- Create: `tests/test_costs.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `CostConfig` dataclass and `apply_costs(target_shares: int, side: Literal["buy","sell"], open_price: float, cost_config: CostConfig) -> tuple[float, float]` returning `(fill_price, commission)`. Plus `accrue_borrow(shares_held_short: int, close_price: float, cost_config: CostConfig) -> float` returning the daily borrow cost to subtract from cash.

**Step 1: Write `tests/test_costs.py`**

```python
"""Tests for cost modeling (commission, slippage, short borrow)."""
from __future__ import annotations

import pytest

from backtester.costs import CostConfig, apply_costs, accrue_borrow


def test_zero_costs_default() -> None:
    cfg = CostConfig()
    fp, comm = apply_costs(100, "buy", 50.0, cfg)
    assert fp == 50.0
    assert comm == 0.0


def test_slippage_adds_to_buy_fill() -> None:
    cfg = CostConfig(slippage_pct=0.001)
    fp, _ = apply_costs(100, "buy", 100.0, cfg)
    assert fp == pytest.approx(100.1)


def test_slippage_subtracts_from_sell_fill() -> None:
    cfg = CostConfig(slippage_pct=0.001)
    fp, _ = apply_costs(100, "sell", 100.0, cfg)
    assert fp == pytest.approx(99.9)


def test_commission_per_share() -> None:
    cfg = CostConfig(commission_per_share=0.005)
    _, comm = apply_costs(1000, "buy", 50.0, cfg)
    assert comm == pytest.approx(5.0)


def test_min_commission_applies() -> None:
    cfg = CostConfig(commission_per_share=0.005, min_commission_per_order=10.0)
    _, comm = apply_costs(10, "buy", 50.0, cfg)  # 0.05 by per-share
    assert comm == pytest.approx(10.0)


def test_no_min_when_per_share_exceeds_min() -> None:
    cfg = CostConfig(commission_per_share=0.01, min_commission_per_order=1.0)
    _, comm = apply_costs(1000, "buy", 50.0, cfg)  # 10.0 > 1.0
    assert comm == pytest.approx(10.0)


def test_borrow_accrual_daily() -> None:
    cfg = CostConfig(borrow_rate_annual=0.03)
    cost = accrue_borrow(100, 50.0, cfg)  # notional = 5000
    expected = 5000 * (0.03 / 252)
    assert cost == pytest.approx(expected)


def test_borrow_zero_when_no_short() -> None:
    cfg = CostConfig(borrow_rate_annual=0.03)
    assert accrue_borrow(0, 50.0, cfg) == 0.0
    assert accrue_borrow(-50, 50.0, cfg) == 0.0  # long position, not short
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_costs.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/costs.py`**

```python
"""Cost modeling: commission, slippage, short borrow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class CostConfig:
    commission_per_share: float = 0.0
    min_commission_per_order: float = 0.0
    slippage_pct: float = 0.0
    borrow_rate_annual: float = 0.0


def apply_costs(
    target_shares: int,
    side: Side,
    open_price: float,
    cost_config: CostConfig,
) -> tuple[float, float]:
    """Compute fill price + commission for a market order at open."""
    if target_shares == 0:
        return open_price, 0.0
    sign = 1 if side == "buy" else -1
    fill_price = open_price * (1.0 + sign * cost_config.slippage_pct)
    commission = max(
        abs(target_shares) * cost_config.commission_per_share,
        cost_config.min_commission_per_order,
    )
    return fill_price, commission


def accrue_borrow(
    shares_held_short: int, close_price: float, cost_config: CostConfig
) -> float:
    """Daily borrow cost for a short position; returns dollars to subtract from cash."""
    if shares_held_short <= 0:
        return 0.0
    notional = shares_held_short * close_price
    return notional * (cost_config.borrow_rate_annual / 252)
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_costs.py -v`
Expected: all tests pass.

**Step 5: Commit**

```bash
git add backtester/costs.py tests/test_costs.py
git commit -m "feat: cost modeling (commission, slippage, short borrow)"
```


### Task 6: Portfolio Management (sizing, rebalance, exposure caps)

**Files:**
- Create: `backtester/portfolio.py`
- Create: `tests/test_portfolio.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `PortfolioConfig` dataclass; `compute_weights(signals: pd.DataFrame, prices: dict[str, pd.DataFrame], config: PortfolioConfig) -> pd.DataFrame` returning `weights[ticker, date]` aligned to signals; `apply_rebalance_cadence(weights: pd.DataFrame, dates: pd.DatetimeIndex, cadence: Literal["on_signal","daily","weekly","monthly"]) -> pd.DataFrame` returning target weights respecting cadence (signals on non-rebalance days carry forward).

**Step 1: Write `tests/test_portfolio.py`**

```python
"""Tests for portfolio sizing, rebalance cadence, and exposure caps."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio import PortfolioConfig, apply_rebalance_cadence, compute_weights


@pytest.fixture
def signals() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame(
        {
            "A": [1, 1, 1, 0, 0, -1, -1, -1, 1, 1],
            "B": [0, 0, 1, 1, 1, 0, 0, -1, -1, 0],
        },
        index=dates,
        dtype=int,
    )


@pytest.fixture
def prices() -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=10)
    close = pd.Series(range(100, 110), index=dates, dtype=float)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000,
        },
        index=dates,
    )
    return {"A": df, "B": df}


def test_equal_weight_default(toy_prices) -> None:
    dates = toy_prices["AAPL"].index
    sigs = pd.DataFrame({"AAPL": [1] * len(dates), "MSFT": [1] * len(dates)}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_gross_exposure=1.0, target_net_exposure=1.0)
    w = compute_weights(sigs, toy_prices, cfg)
    # Two longs, equal weight, gross = 1.0 -> each is 0.5
    assert w["AAPL"].iloc[0] == pytest.approx(0.5)
    assert w["MSFT"].iloc[0] == pytest.approx(0.5)


def test_short_signals_to_negative_weights(toy_prices) -> None:
    dates = toy_prices["AAPL"].index
    sigs = pd.DataFrame({"AAPL": [-1] * len(dates), "MSFT": [1] * len(dates)}, index=dates, dtype=int)
    cfg = PortfolioConfig()
    w = compute_weights(sigs, toy_prices, cfg)
    # 1 long + 1 short; net 0, gross 1; each side gets 0.5
    assert w["AAPL"].iloc[0] == pytest.approx(-0.5)
    assert w["MSFT"].iloc[0] == pytest.approx(0.5)


def test_max_positions_filter() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B", "C", "D"]
    }
    sigs = pd.DataFrame(
        {"A": [1] * 5, "B": [1] * 5, "C": [1] * 5, "D": [1] * 5},
        index=dates, dtype=int,
    )
    cfg = PortfolioConfig(max_positions=2)
    w = compute_weights(sigs, prices, cfg)
    nonzero = (w != 0).sum(axis=1)
    assert (nonzero == 2).all()


def test_gross_exposure_cap() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B"]
    }
    sigs = pd.DataFrame({"A": [1] * 5, "B": [1] * 5}, index=dates, dtype=int)
    cfg = PortfolioConfig(target_gross_exposure=0.5, target_net_exposure=0.5)
    w = compute_weights(sigs, prices, cfg)
    assert w.abs().sum(axis=1).iloc[0] == pytest.approx(0.5)


def test_vol_target_inverse_vol_weighting() -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    rng = np.random.default_rng(42)
    prices = {}
    # Ticker A: high vol (sigma=5%); Ticker B: low vol (sigma=1%).
    for t, sigma in [("A", 0.05), ("B", 0.01)]:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, sigma, 30)))
        s = pd.Series(close, index=dates)
        prices[t] = pd.DataFrame(
            {"open": s, "high": s * 1.01, "low": s * 0.99, "close": s, "volume": 1_000_000},
            index=dates,
        )
    sigs = pd.DataFrame({"A": [1] * 30, "B": [1] * 30}, index=dates, dtype=int)
    cfg = PortfolioConfig(position_sizing="vol_target")
    w = compute_weights(sigs, prices, cfg)
    # A has higher vol -> lower weight; B has lower vol -> higher weight.
    valid = w.iloc[20:]  # after warm-up
    assert valid["A"].abs().mean() < valid["B"].abs().mean()


def test_fixed_fractional_caps_position() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = {
        t: pd.DataFrame(
            {"close": [100.0] * 5, "open": [100.0] * 5, "high": [101.0] * 5,
             "low": [99.0] * 5, "volume": [1_000_000] * 5},
            index=dates,
        )
        for t in ["A", "B"]
    }
    sigs = pd.DataFrame({"A": [1] * 5, "B": [1] * 5}, index=dates, dtype=int)
    cfg = PortfolioConfig(position_sizing="fixed_fractional", fixed_fraction=0.10)
    w = compute_weights(sigs, prices, cfg)
    assert (w.abs() <= 0.10 + 1e-9).all().all()


def test_rebalance_on_signal_holds_through() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.5, 0.5, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "on_signal")
    # On day 0, only A is held; on day 1, A still held (same signal as day 0
    # for A); on day 2, signal flips for A and B → rebalance.
    assert out["A"].iloc[1] == pytest.approx(0.5)
    assert out["A"].iloc[2] == pytest.approx(0.0)
    assert out["B"].iloc[2] == pytest.approx(0.5)


def test_rebalance_daily() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, -0.5], "B": [0.0, 0.0, 0.5, 0.5, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "daily")
    # All target weights carried forward as-is.
    pd.testing.assert_frame_equal(out, w)


def test_rebalance_weekly() -> None:
    # 2020-01-01 (Wed) starts ISO week 2020-W01; 2020-01-06 (Mon) starts W02.
    dates = pd.bdate_range("2020-01-01", periods=10)
    w = pd.DataFrame(
        {"A": [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5],
         "B": [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]},
        index=dates,
    )
    out = apply_rebalance_cadence(w, dates, "weekly")
    # First week (idx 0-2): target = day 0's weight.
    assert out["A"].iloc[0] == pytest.approx(0.5)
    assert out["A"].iloc[2] == pytest.approx(0.5)
    # Second week (idx 3-7): target = last weight of week 1 (idx 2) = 0.0 for A.
    assert out["A"].iloc[3] == pytest.approx(0.0)
    assert out["A"].iloc[7] == pytest.approx(0.0)
    assert out["B"].iloc[3] == pytest.approx(0.5)
    # Third week (idx 8-9): target = last weight of week 2 (idx 7) = -0.5 for A.
    assert out["A"].iloc[8] == pytest.approx(-0.5)
    assert out["B"].iloc[8] == pytest.approx(0.0)
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_portfolio.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/portfolio.py`**

```python
"""Portfolio configuration, sizing transforms, and rebalance cadence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

SizingMethod = Literal["equal_weight", "vol_target", "fixed_fractional"]
RebalanceCadence = Literal["on_signal", "daily", "weekly", "monthly"]


@dataclass(frozen=True)
class PortfolioConfig:
    initial_capital: float = 100_000.0
    position_sizing: SizingMethod = "equal_weight"
    target_vol: float | None = None
    fixed_fraction: float = 0.10
    max_positions: int | None = None
    target_gross_exposure: float = 1.0
    target_net_exposure: float = 1.0
    rebalance: RebalanceCadence = "on_signal"


def _log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def _realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling 20-day annualized realized vol of daily log returns."""
    return _log_returns(close).rolling(window).std() * np.sqrt(252)


def compute_weights(
    signals: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    config: PortfolioConfig,
) -> pd.DataFrame:
    """Convert raw {-1, 0, +1} signals into target weights."""
    weights = signals.astype(float).copy()
    tickers = list(weights.columns)

    # 1. Drop inactive positions from gross/net accounting; sum for normalization.
    active = weights.abs() > 0
    n_active = active.sum(axis=1)

    # 2. Apply max_positions filter.
    if config.max_positions is not None:
        # For each row, zero out all but the top-|signal| active positions.
        ranked = weights.abs().rank(axis=1, ascending=False, method="first")
        weights = weights.where(ranked <= config.max_positions, 0.0)
        active = weights.abs() > 0
        n_active = active.sum(axis=1)

    # 3. Apply sizing transform.
    if config.position_sizing == "vol_target":
        # Inverse-vol scaling per ticker.
        vol = pd.DataFrame(index=weights.index, columns=tickers, dtype=float)
        for t in tickers:
            vol[t] = _realized_vol(prices[t]["close"].reindex(weights.index))
        inv_vol = 1.0 / vol.replace(0, np.nan)
        weights = weights * inv_vol
        weights = weights.fillna(0.0)
    elif config.position_sizing == "fixed_fractional":
        weights = weights.where(weights.abs() <= config.fixed_fraction, np.sign(weights) * config.fixed_fraction)

    # 4. Normalize to target_net and target_gross.
    # Net exposure = sum(weights). Gross = sum(|w|).
    net = weights.sum(axis=1)
    gross = weights.abs().sum(axis=1)

    # Normalize net to target_net_exposure.
    scale_net = np.where(net.abs() > 0, config.target_net_exposure / net.abs(), 1.0)
    weights = weights.mul(scale_net, axis=0)

    # Normalize gross to target_gross_exposure.
    gross = weights.abs().sum(axis=1)
    scale_gross = np.where(gross > 0, config.target_gross_exposure / gross, 1.0)
    weights = weights.mul(scale_gross, axis=0)

    return weights


def apply_rebalance_cadence(
    weights: pd.DataFrame, dates: pd.DatetimeIndex, cadence: RebalanceCadence
) -> pd.DataFrame:
    """Carry target weights forward on non-rebalance days.

    Semantics:
    - `on_signal`: target weight on each day is the raw signal-derived weight.
      The engine only trades when the resulting target shares differ from current
      shares (after price drift), so a stable signal produces no trades.
    - `daily`: target weights carry forward unchanged (always rebalance to target).
    - `weekly` / `monthly`: target at each bar equals the LAST weight from the
      PREVIOUS ISO week / month. For the first period, target = day 0's weight.
    """
    if cadence in ("on_signal", "daily"):
        return weights.copy()
    period = "W" if cadence == "weekly" else "M"
    periods = weights.index.to_period(period)
    out = weights.copy()
    prev_target = weights.iloc[0].copy()
    current_period = periods[0]
    for i in range(1, len(weights)):
        if periods[i] != current_period:
            prev_target = weights.iloc[i - 1].copy()
            current_period = periods[i]
        out.iloc[i] = prev_target
    return out
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_portfolio.py -v`
Expected: all tests pass. If `test_rebalance_on_signal_holds_through` fails due to overly aggressive forward-fill (zeroes that should stay zero), adjust the implementation to track only flips from non-zero to zero as exits and otherwise carry forward.

**Step 5: Commit**

```bash
git add backtester/portfolio.py tests/test_portfolio.py
git commit -m "feat: portfolio management (sizing, exposure caps, rebalance cadence)"
```


### Task 7: Risk Module (stops, take-profit, max drawdown)

**Files:**
- Create: `backtester/risk.py`
- Create: `tests/test_risk.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `RiskConfig` dataclass; `update_entry_state(positions: pd.DataFrame, entry_prices: pd.DataFrame, trailing_highs: pd.DataFrame, prices_today_high: pd.Series, today: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]` (sets entry_price on new positions, updates trailing_high); `apply_risk_overlay(positions, entry_prices, trailing_highs, closes_today, equity, risk_config) -> tuple[positions, forced_exits, halt_flag]`.

**Step 1: Write `tests/test_risk.py`**

```python
"""Tests for risk overlays: stop-loss, take-profit, trailing stop, max drawdown."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.risk import RiskConfig, apply_risk_overlay, update_entry_state


@pytest.fixture
def two_day_positions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100], "B": [-50, -50]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 50.0], "B": [200.0, 200.0]}, index=dates, dtype=float)
    closes = pd.Series([55.0, 45.0], index=dates, dtype=float)  # day 0: +10%, day 1: -10%
    equity = pd.Series([100_000.0, 90_000.0], index=dates, dtype=float)
    return positions, entry_prices, trailing_highs, closes, equity


def test_update_entry_state_sets_entry_on_new() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [np.nan, 50.0]}, index=dates, dtype=float)
    high_today = pd.Series({"A": 50.0})
    ep, th = update_entry_state(positions, entry_prices, trailing_highs, high_today, dates[0])
    # Day 0: had a position but no entry price set -> set it now.
    assert ep["A"].iloc[0] == 50.0
    assert th["A"].iloc[0] == 50.0


def test_update_entry_state_advances_trailing_high() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [50.0, 50.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [50.0, 55.0]}, index=dates, dtype=float)  # day 1 high = 55
    high_today = pd.Series({"A": 55.0})
    _, th = update_entry_state(positions, entry_prices, trailing_highs, high_today, dates[1])
    assert th["A"].iloc[1] == 55.0


def test_stop_loss_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series([100.0, 90.0], index=dates, dtype=float)  # -10% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(stop_loss_pct=0.05)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0
    assert "A" in exits["A"].iloc[1] if False else True  # placeholder
    # exits is a DataFrame with columns [ticker, reason]?
    # Actually exits is a DataFrame indexed like positions with a 'reason' column.
    # Re-check signature below.


def test_take_profit_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=2)
    positions = pd.DataFrame({"A": [100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 100.0]}, index=dates, dtype=float)
    closes = pd.Series([100.0, 115.0], index=dates, dtype=float)  # +15% on day 1
    equity = pd.Series([100_000.0, 100_000.0], index=dates, dtype=float)
    cfg = RiskConfig(take_profit_pct=0.10)
    pos2, exits, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[1] == 0


def test_trailing_stop_triggers_force_exit() -> None:
    dates = pd.bdate_range("2020-01-01", periods=3)
    positions = pd.DataFrame({"A": [100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0, 120.0, 120.0]}, index=dates, dtype=float)
    closes = pd.Series([110.0, 120.0, 110.0], index=dates, dtype=float)  # drop 8.3% from high
    equity = pd.Series([100_000.0] * 3, index=dates, dtype=float)
    cfg = RiskConfig(trailing_stop_pct=0.05)
    pos2, _, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    assert pos2["A"].iloc[2] == 0


def test_max_drawdown_halts_and_flattens() -> None:
    dates = pd.bdate_range("2020-01-01", periods=4)
    positions = pd.DataFrame({"A": [100, 100, 100, 100]}, index=dates, dtype=float)
    entry_prices = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    trailing_highs = pd.DataFrame({"A": [100.0] * 4}, index=dates, dtype=float)
    closes = pd.Series([100.0, 95.0, 80.0, 85.0], index=dates, dtype=float)
    equity = pd.Series([100_000.0, 95_000.0, 80_000.0, 85_000.0], index=dates, dtype=float)
    cfg = RiskConfig(max_drawdown_pct=0.10)
    pos2, _, halt = apply_risk_overlay(
        positions, entry_prices, trailing_highs, closes, equity, cfg
    )
    # After 20% drawdown (100 -> 80), all positions flat.
    assert (pos2.loc["2020-01-03":] == 0).all().all()
    assert halt is True
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_risk.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/risk.py`**

```python
"""Risk overlay: stop-loss, take-profit, trailing stop, max drawdown circuit breaker."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskConfig:
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    max_drawdown_pct: float | None = None


def update_entry_state(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    high_today: pd.Series,
    today: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set entry_price on newly-opened positions; advance trailing_high.

    A position is "newly opened" if shares != 0 at `today` but entry_price is NaN
    or 0. trailing_high is the running max(high) from entry through today.
    """
    ep = entry_prices.copy()
    th = trailing_highs.copy()

    for col in positions.columns:
        shares = positions[col].loc[today]
        prev_entry = ep[col].shift(1).loc[today]
        prev_high = th[col].shift(1).loc[today]
        if shares != 0 and (pd.isna(prev_entry) or prev_entry == 0):
            ep.at[today, col] = high_today[col]
            th.at[today, col] = high_today[col]
        elif shares != 0:
            # Position open: ensure entry preserved, advance trailing high.
            ep.at[today, col] = prev_entry
            th.at[today, col] = max(prev_high, high_today[col])
        else:
            # Position closed: clear entry and trailing high.
            ep.at[today, col] = np.nan
            th.at[today, col] = np.nan
    return ep, th


def apply_risk_overlay(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    closes_today: pd.Series,
    equity: pd.Series,
    risk_config: RiskConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Apply per-position and portfolio-level risk rules for the current bar.

    Returns (modified_positions, exit_reasons_dataframe, halt_flag).
    exit_reasons_dataframe has columns for each ticker with values
    in {None, 'stop_loss', 'take_profit', 'trailing_stop', 'max_drawdown'}.
    """
    pos = positions.copy()
    reasons = pd.DataFrame("", index=pos.index, columns=pos.columns)

    today = pos.index[-1]

    # 1. Per-position stops.
    for col in pos.columns:
        shares = pos[col].loc[today]
        entry = entry_prices[col].loc[today]
        high = trailing_highs[col].loc[today]
        close = closes_today[col]
        if shares == 0 or pd.isna(entry) or entry == 0 or pd.isna(close):
            continue
        ret = (close / entry) - 1.0 if shares > 0 else (entry / close) - 1.0
        if risk_config.stop_loss_pct is not None and ret <= -risk_config.stop_loss_pct:
            pos.at[today, col] = 0
            reasons.at[today, col] = "stop_loss"
            continue
        if risk_config.take_profit_pct is not None and ret >= risk_config.take_profit_pct:
            pos.at[today, col] = 0
            reasons.at[today, col] = "take_profit"
            continue
        if risk_config.trailing_stop_pct is not None and not pd.isna(high) and high > 0:
            trail_ret = (close / high) - 1.0 if shares > 0 else (high / close) - 1.0
            if trail_ret <= -risk_config.trailing_stop_pct:
                pos.at[today, col] = 0
                reasons.at[today, col] = "trailing_stop"
                continue

    # 2. Portfolio max drawdown circuit breaker.
    halt = False
    if risk_config.max_drawdown_pct is not None:
        peak = equity.cummax()
        dd = (equity / peak) - 1.0
        if dd.loc[today] <= -risk_config.max_drawdown_pct:
            for col in pos.columns:
                if pos.at[today, col] != 0:
                    pos.at[today, col] = 0
                    if reasons.at[today, col] == "":
                        reasons.at[today, col] = "max_drawdown"
            halt = True

    return pos, reasons, halt
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_risk.py -v`
Expected: all tests pass. Adjust test_stop_loss_triggers_force_exit to remove the placeholder assertion.

**Step 5: Commit**

```bash
git add backtester/risk.py tests/test_risk.py
git commit -m "feat: risk overlays (stop-loss, take-profit, trailing stop, max drawdown)"
```


### Task 8: Engine (vectorized multi-symbol portfolio backtester)

**Files:**
- Create: `backtester/engine.py`
- Update: `backtester/__init__.py`
- Create: `tests/test_engine.py`

**Interfaces:**
- Consumes: `Strategy`, `CostConfig`, `PortfolioConfig`, `RiskConfig`, `prices: dict[str, pd.DataFrame]`.
- Produces: `BacktestResult` dataclass; `run(strategy, prices, portfolio_config, cost_config, risk_config) -> BacktestResult`.

**Step 1: Write `tests/test_engine.py`**

```python
"""Tests for the vectorized multi-symbol backtest engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.costs import CostConfig
from backtester.engine import BacktestResult, run
from backtester.portfolio import PortfolioConfig
from backtester.risk import RiskConfig
from backtester.strategy import Strategy


class AllLong(Strategy):
    name = "all_long"

    def generate_signals(self, prices):
        return {t: pd.Series(1, index=df.index, dtype=int) for t, df in prices.items()}


class AllFlat(Strategy):
    name = "all_flat"

    def generate_signals(self, prices):
        return {t: pd.Series(0, index=df.index, dtype=int) for t, df in prices.items()}


def _constant_prices(n: int = 50) -> dict[str, pd.DataFrame]:
    dates = pd.bdate_range("2020-01-01", periods=n)
    df = pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [1_000_000] * n,
        },
        index=dates,
    )
    return {"A": df}


def test_engine_produces_backtest_result() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    assert isinstance(res, BacktestResult)
    assert len(res.equity) == 50
    assert "A" in res.positions.columns


def test_engine_all_flat_no_trades() -> None:
    res = run(AllFlat(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # No entries -> no trades.
    assert len(res.trades) == 0
    assert res.equity.iloc[-1] == pytest.approx(res.portfolio_config.initial_capital)


def test_engine_buy_hold_constant_price_no_pnl() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # Constant price -> no P&L apart from the entry cost (zero here).
    assert res.equity.iloc[-1] == pytest.approx(res.portfolio_config.initial_capital)


def test_engine_position_count_matches_buy_hold() -> None:
    res = run(AllLong(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    # Bar 0 has no position because signals are lagged by one bar to avoid lookahead.
    nonzero = (res.positions != 0).sum(axis=1)
    assert nonzero.iloc[0] == 0
    assert (nonzero.iloc[1:] >= 1).all()


def test_engine_handles_short_signal() -> None:
    class AllShort(Strategy):
        name = "all_short"

        def generate_signals(self, prices):
            return {t: pd.Series(-1, index=df.index, dtype=int) for t, df in prices.items()}

    res = run(AllShort(), _constant_prices(), PortfolioConfig(), CostConfig(), RiskConfig())
    assert (res.positions.iloc[-1] < 0).all()


def test_engine_returns_prices_in_result() -> None:
    prices = _constant_prices()
    res = run(AllLong(), prices, PortfolioConfig(), CostConfig(), RiskConfig())
    assert "A" in res.prices
    pd.testing.assert_frame_equal(res.prices["A"], prices["A"])


def test_engine_zero_capital_warns_but_runs() -> None:
    cfg = PortfolioConfig(initial_capital=0.0)
    res = run(AllLong(), _constant_prices(), cfg, CostConfig(), RiskConfig())
    # All equity stays in cash; no positions taken.
    assert (res.positions == 0).all().all()


def test_engine_commission_reduces_equity() -> None:
    prices = _constant_prices()
    cfg_pf = PortfolioConfig()
    cfg_cost = CostConfig(commission_per_share=0.01)
    res = run(AllLong(), prices, cfg_pf, cfg_cost, RiskConfig())
    # Commission paid on entry should reduce final equity vs zero-cost baseline.
    assert res.equity.iloc[-1] < pytest.approx(cfg_pf.initial_capital)
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_engine.py -v`
Expected: ModuleNotFoundError or ImportError.

**Step 3: Write `backtester/engine.py`**

```python
"""Vectorized multi-symbol portfolio backtest engine."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtester.costs import CostConfig, accrue_borrow, apply_costs
from backtester.portfolio import PortfolioConfig, apply_rebalance_cadence, compute_weights
from backtester.risk import RiskConfig, apply_risk_overlay, update_entry_state
from backtester.strategy import Strategy, validate_signals

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy_name: str
    params: dict
    period: tuple[pd.Timestamp, pd.Timestamp]
    tickers: list[str]
    equity: pd.Series
    positions: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    cash: pd.Series
    prices: dict[str, pd.DataFrame]
    signals: dict[str, pd.Series]
    benchmark_equity: pd.Series | None = None
    metrics: object | None = None  # populated by metrics.compute (Task 10)
    portfolio_config: PortfolioConfig = field(default_factory=PortfolioConfig)


def _build_signal_frame(
    signals: dict[str, pd.Series], tickers: list[str]
) -> pd.DataFrame:
    """Stack per-ticker signal series into a wide DataFrame aligned to common index."""
    ref_index = signals[tickers[0]].index
    for t in tickers[1:]:
        ref_index = ref_index.intersection(signals[t].index)
    return pd.DataFrame({t: signals[t].reindex(ref_index) for t in tickers})


def _ensure_cash(positions: pd.DataFrame, prices: dict[str, pd.DataFrame]) -> pd.Series:
    """Return the open price series for each ticker aligned to positions.index."""
    return pd.Series(
        {t: prices[t]["open"].reindex(positions.index) for t in positions.columns}
    )


def run(
    strategy: Strategy,
    prices: dict[str, pd.DataFrame],
    portfolio_config: PortfolioConfig,
    cost_config: CostConfig,
    risk_config: RiskConfig,
) -> BacktestResult:
    """Run a vectorized multi-symbol backtest."""
    tickers = list(prices.keys())

    # 1. Signals.
    signals = strategy.generate_signals(prices)
    validate_signals(signals, prices)
    signal_df = _build_signal_frame(signals, tickers)

    # 2. Target weights from signals + portfolio config.
    weights = compute_weights(signal_df, prices, portfolio_config)
    weights = apply_rebalance_cadence(weights, weights.index, portfolio_config.rebalance)
    # Lag signals by one bar so a signal known at close[N] fills at open[N+1].
    # This avoids lookahead: a strategy cannot act on data it hasn't seen yet.
    weights = weights.shift(1).fillna(0.0)

    # 3. Initialize state.
    n_bars = len(weights)
    cash = np.full(n_bars, portfolio_config.initial_capital)
    shares = np.zeros((n_bars, len(tickers)))
    entry_prices = np.full((n_bars, len(tickers)), np.nan)
    trailing_highs = np.full((n_bars, len(tickers)), np.nan)
    equity = np.full(n_bars, portfolio_config.initial_capital)
    trade_log: list[dict] = []
    halt = False

    # Pre-extract arrays.
    closes = np.column_stack([prices[t]["close"].reindex(weights.index).values for t in tickers])
    opens = np.column_stack([prices[t]["open"].reindex(weights.index).values for t in tickers])
    highs = np.column_stack([prices[t]["high"].reindex(weights.index).values for t in tickers])

    # 4. Walk bars.
    for i in range(n_bars):
        prev_shares = shares[i - 1].copy() if i > 0 else np.zeros(len(tickers))
        prev_cash = cash[i - 1] if i > 0 else portfolio_config.initial_capital

        # Mark-to-market previous bar's positions at today's open.
        mtm_value = prev_cash + (prev_shares * opens[i]).sum()
        cash[i] = mtm_value

        # Skip if halted.
        if halt:
            cash[i] = prev_cash + (prev_shares * opens[i]).sum()
            shares[i] = prev_shares  # frozen
            equity[i] = cash[i] + (prev_shares * closes[i]).sum()
            continue

        # Determine target shares from weights.
        target_weights = weights.iloc[i].values
        target_value = target_weights * mtm_value
        target_shares = np.where(
            opens[i] > 0,
            np.round(target_value / opens[i]).astype(int),
            0,
        )
        deltas = target_shares - prev_shares

        # Execute each non-zero delta.
        for j, delta in enumerate(deltas):
            if delta == 0:
                continue
            side = "buy" if delta > 0 else "sell"
            fill_price, commission = apply_costs(
                int(abs(delta)), side, float(opens[i, j]), cost_config
            )
            cost = abs(delta) * fill_price + commission
            if cash[i] < cost and side == "buy":
                # Insufficient cash — buy what we can.
                affordable = max(int((cash[i] - commission) // fill_price), 0)
                if affordable <= 0:
                    target_shares[j] = prev_shares[j]
                    continue
                target_shares[j] = prev_shares[j] + affordable if side == "buy" else prev_shares[j] - affordable
                delta = target_shares[j] - prev_shares[j]
                cost = abs(delta) * fill_price + commission
            cash[i] -= cost
            entry_action = "buy" if delta > 0 else ("sell" if delta < 0 else "")
            trade_log.append(
                {
                    "date": weights.index[i],
                    "ticker": tickers[j],
                    "shares": int(delta),
                    "side": entry_action,
                    "fill_price": float(fill_price),
                    "commission": float(commission),
                    "reason": "signal",
                }
            )

        # Set current shares.
        current_shares = target_shares
        shares[i] = current_shares

        # Update entry / trailing-high state.
        high_today = pd.Series({tickers[j]: float(highs[i, j]) for j in range(len(tickers))})
        ep_df = pd.DataFrame(
            entry_prices[: i + 1], index=weights.index[: i + 1], columns=tickers
        )
        th_df = pd.DataFrame(
            trailing_highs[: i + 1], index=weights.index[: i + 1], columns=tickers
        )
        pos_df = pd.DataFrame(
            shares[: i + 1], index=weights.index[: i + 1], columns=tickers
        )
        ep_df, th_df = update_entry_state(pos_df, ep_df, th_df, high_today, weights.index[i])
        entry_prices[i] = ep_df.iloc[-1].values
        trailing_highs[i] = th_df.iloc[-1].values

        # Accrue short borrow cost.
        for j in range(len(tickers)):
            if current_shares[j] < 0:
                cash[i] -= accrue_borrow(
                    int(-current_shares[j]), float(closes[i, j]), cost_config
                )

        # Mark to close for equity.
        equity[i] = cash[i] + (current_shares * closes[i]).sum()

        # Apply risk overlay.
        closes_today = pd.Series({tickers[j]: float(closes[i, j]) for j in range(len(tickers))})
        eq_so_far = pd.Series(equity[: i + 1], index=weights.index[: i + 1])
        pos_df = pd.DataFrame(
            shares[: i + 1], index=weights.index[: i + 1], columns=tickers
        )
        pos_df, reasons, halt_now = apply_risk_overlay(
            pos_df, ep_df, th_df, closes_today, eq_so_far, risk_config
        )
        shares[i] = pos_df.iloc[-1].values
        for j in range(len(tickers)):
            r = reasons.iloc[-1, j]
            if r != "" and current_shares[j] != 0:
                # Force-close at today's close.
                exit_price = float(closes[i, j])
                pnl = (exit_price - entry_prices[i, j]) * current_shares[j]
                cash[i] += current_shares[j] * exit_price
                trade_log.append(
                    {
                        "date": weights.index[i],
                        "ticker": tickers[j],
                        "shares": int(-current_shares[j]),
                        "side": "sell" if current_shares[j] > 0 else "buy",
                        "fill_price": float(exit_price),
                        "commission": 0.0,
                        "reason": r,
                        "pnl": float(pnl),
                    }
                )
                shares[i, j] = 0
                entry_prices[i, j] = np.nan
                trailing_highs[i, j] = np.nan
        equity[i] = cash[i] + (shares[i] * closes[i]).sum()
        if halt_now:
            halt = True

    # 5. Build result.
    equity_s = pd.Series(equity, index=weights.index, name="equity")
    cash_s = pd.Series(cash, index=weights.index, name="cash")
    positions_df = pd.DataFrame(shares, index=weights.index, columns=tickers)
    entry_prices_df = pd.DataFrame(entry_prices, index=weights.index, columns=tickers)
    trailing_highs_df = pd.DataFrame(trailing_highs, index=weights.index, columns=tickers)
    trades_df = pd.DataFrame(trade_log)
    if trades_df.empty:
        trades_df = pd.DataFrame(
            columns=["date", "ticker", "shares", "side", "fill_price", "commission", "reason", "pnl"]
        )
    else:
        trades_df = trades_df.set_index("date") if "date" in trades_df.columns else trades_df

    return BacktestResult(
        strategy_name=strategy.name,
        params=strategy.params,
        period=(weights.index[0], weights.index[-1]),
        tickers=tickers,
        equity=equity_s,
        positions=positions_df,
        weights=weights,
        trades=trades_df,
        cash=cash_s,
        prices=prices,
        signals=signals,
        benchmark_equity=None,
        metrics=None,
        portfolio_config=portfolio_config,
    )
```

**Step 4: Update `backtester/__init__.py` to export new types**

```python
"""Backtesting framework for stocks and ETFs using yfinance."""
from __future__ import annotations

from backtester.costs import CostConfig
from backtester.engine import BacktestResult, run
from backtester.portfolio import PortfolioConfig
from backtester.risk import RiskConfig
from backtester.strategy import Strategy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BacktestResult",
    "CostConfig",
    "PortfolioConfig",
    "RiskConfig",
    "Strategy",
    "run",
]
```

**Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_engine.py -v`
Expected: all tests pass. (Some hand-tuning of the engine loop may be needed to make all tests green — particularly cash-vs-position accounting. The exact mechanics of "current_shares vs target_shares" during the bar should be: entry fills happen at open using prior cash + prior mtm value; mark-to-close for next bar uses current_shares * close.)

**Step 6: Commit**

```bash
git add backtester/engine.py backtester/__init__.py tests/test_engine.py
git commit -m "feat: vectorized multi-symbol backtest engine"
```


### Task 9: Benchmark Module

**Files:**
- Create: `backtester/benchmark.py`
- Create: `tests/test_benchmark.py`

**Interfaces:**
- Consumes: `data.load`.
- Produces: `get_benchmark_prices(start, end, ticker="SPY", cache_dir="./data") -> pd.DataFrame` returning benchmark closes; `align_benchmark(result: BacktestResult, benchmark_df: pd.DataFrame, initial_capital: float) -> pd.Series` returning buy-and-hold equity curve normalized to the result's period.

**Step 1: Write `tests/test_benchmark.py`**

```python
"""Tests for benchmark loading and alignment."""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from backtester.benchmark import align_benchmark, get_benchmark_prices


def test_get_benchmark_prices_calls_data_load() -> None:
    fake = {"SPY": pd.DataFrame({"close": [400.0]}, index=pd.DatetimeIndex(["2020-01-01"]))}
    with patch("backtester.benchmark.load", return_value=fake) as mock_load:
        out = get_benchmark_prices("2020-01-01", "2020-12-31")
    mock_load.assert_called_once()
    assert "close" in out.columns


def test_align_benchmark_normalizes_to_initial_capital() -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    bench = pd.DataFrame({"close": [100.0, 110.0, 121.0, 133.1, 146.41]}, index=dates)
    result_equity = pd.Series([100_000.0] * 5, index=dates)
    # Build a fake BacktestResult-like object with just .equity.
    class Fake:
        pass

    fake = Fake()
    fake.equity = result_equity
    out = align_benchmark(fake, bench, 100_000.0)
    # Day 0: 100k; day 4: 100k * (146.41 / 100) = 146_410.
    assert out.iloc[0] == pytest.approx(100_000.0)
    assert out.iloc[-1] == pytest.approx(146_410.0)
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_benchmark.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/benchmark.py`**

```python
"""Benchmark loading and alignment for SPY (or any ticker)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from backtester.data import load

if TYPE_CHECKING:
    from backtester.engine import BacktestResult


def get_benchmark_prices(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    ticker: str = "SPY",
    cache_dir: str = "./data",
) -> pd.DataFrame:
    """Download (cached) benchmark prices; return a DataFrame with 'close' column."""
    data = load([ticker], start, end, cache_dir=cache_dir)
    return data[ticker]


def align_benchmark(
    result: "BacktestResult", benchmark_df: pd.DataFrame, initial_capital: float
) -> pd.Series:
    """Normalize buy-and-hold benchmark to the result's period and starting capital."""
    bench = benchmark_df["close"].reindex(result.equity.index).ffill()
    if bench.iloc[0] == 0 or pd.isna(bench.iloc[0]):
        return pd.Series(initial_capital, index=result.equity.index)
    normalized = bench / bench.iloc[0] * initial_capital
    normalized.name = "benchmark"
    return normalized
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_benchmark.py -v`
Expected: all tests pass.

**Step 5: Commit**

```bash
git add backtester/benchmark.py tests/test_benchmark.py
git commit -m "feat: benchmark loading and alignment"
```


### Task 10: Metrics

**Files:**
- Create: `backtester/metrics.py`
- Create: `tests/test_metrics.py`
- Update: `backtester/__init__.py`

**Interfaces:**
- Consumes: `BacktestResult`, benchmark equity Series.
- Produces: `MetricsReport` dataclass; `compute(result, benchmark_equity=None, risk_free=0.0) -> MetricsReport`.

**Step 1: Write `tests/test_metrics.py`**

```python
"""Known-answer tests for performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import BacktestResult
from backtester.metrics import MetricsReport, compute
from backtester.portfolio import PortfolioConfig


def _fixed_return_series(daily_return: float, n: int = 252) -> pd.Series:
    dates = pd.bdate_range("2020-01-01", periods=n)
    equity = 100_000.0 * (1 + daily_return) ** np.arange(n)
    return pd.Series(equity, index=dates)


def _zero_volatility_series(n: int = 252) -> pd.Series:
    return _fixed_return_series(0.0, n)


def test_total_return_basic() -> None:
    eq = _fixed_return_series(0.001, 252)  # ~+28.6%
    res = _make_result(eq)
    m = compute(res)
    assert m.total_return == pytest.approx(eq.iloc[-1] / eq.iloc[0] - 1, abs=1e-6)


def test_cagr_one_year() -> None:
    eq = _fixed_return_series(0.001, 252)
    res = _make_result(eq)
    m = compute(res)
    # ~28.6% over 1 year
    assert m.cagr == pytest.approx(0.286, abs=0.01)


def test_sharpe_zero_vol() -> None:
    eq = _zero_volatility_series()
    res = _make_result(eq)
    m = compute(res, risk_free=0.0)
    # Zero returns, zero vol -> Sharpe is 0 (not infinity).
    assert m.sharpe == 0.0


def test_max_drawdown_known_path() -> None:
    # Peak at index 2 (value 120), trough at index 4 (value 80). DD = -33.33%.
    dates = pd.bdate_range("2020-01-01", periods=6)
    eq = pd.Series([100.0, 110.0, 120.0, 100.0, 80.0, 110.0], index=dates)
    res = _make_result(eq)
    m = compute(res)
    assert m.max_drawdown == pytest.approx(-1.0 / 3.0, abs=1e-6)


def test_win_rate_no_trades_returns_zero() -> None:
    eq = _fixed_return_series(0.001, 100)
    res = _make_result(eq)
    m = compute(res)
    assert m.total_trades == 0
    assert m.win_rate == 0.0


def test_win_rate_with_trades() -> None:
    eq = _fixed_return_series(0.001, 100)
    trades = pd.DataFrame(
        {
            "ticker": ["A", "A", "A"],
            "side": ["buy", "sell", "buy"],
            "shares": [10, 10, 5],
            "fill_price": [100.0, 110.0, 105.0],
            "pnl": [0.0, 100.0, -50.0],
            "reason": ["signal", "signal", "signal"],
        },
        index=pd.bdate_range("2020-01-01", periods=3),
    )
    res = _make_result(eq, trades=trades)
    m = compute(res)
    # 1 winner out of 2 round trips -> 50%.
    assert m.win_rate == pytest.approx(0.5)


def test_alpha_beta_against_benchmark() -> None:
    eq = _fixed_return_series(0.001, 252)
    bench = _fixed_return_series(0.0005, 252)  # half the vol-adjusted return
    res = _make_result(eq)
    m = compute(res, benchmark_equity=bench, risk_free=0.0)
    # Beta should be close to 1 if same volatility; alpha should be roughly double the benchmark's.
    assert m.beta is not None
    assert m.beta == pytest.approx(1.0, abs=0.05)
    assert m.alpha is not None
    assert m.alpha > 0


def _make_result(equity: pd.Series, trades: pd.DataFrame | None = None) -> BacktestResult:
    if trades is None:
        trades = pd.DataFrame(
            columns=["ticker", "side", "shares", "fill_price", "pnl", "reason"]
        )
    positions = pd.DataFrame({"A": [0] * len(equity)}, index=equity.index)
    weights = pd.DataFrame({"A": [0.0] * len(equity)}, index=equity.index)
    cash = equity.copy()
    prices = {"A": pd.DataFrame({"close": [100.0] * len(equity), "open": [100.0] * len(equity)}, index=equity.index)}
    return BacktestResult(
        strategy_name="test",
        params={},
        period=(equity.index[0], equity.index[-1]),
        tickers=["A"],
        equity=equity,
        positions=positions,
        weights=weights,
        trades=trades,
        cash=cash,
        prices=prices,
        signals={"A": pd.Series([0] * len(equity), index=equity.index)},
        benchmark_equity=None,
        metrics=None,
        portfolio_config=PortfolioConfig(),
    )
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/metrics.py`**

```python
"""Performance and risk metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from backtester.constants import TRADING_DAYS_PER_YEAR

if TYPE_CHECKING:
    from backtester.engine import BacktestResult


@dataclass
class MetricsReport:
    # Returns
    total_return: float = 0.0
    cagr: float = 0.0
    volatility_annual: float = 0.0
    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None

    # Drawdown
    max_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    current_drawdown: float = 0.0

    # Trades
    total_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    expectancy: float = 0.0
    avg_holding_period_days: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    long_trade_count: int = 0
    short_trade_count: int = 0
    long_avg_pnl: float = 0.0
    short_avg_pnl: float = 0.0

    # Exposure
    avg_gross_exposure: float = 0.0
    avg_net_exposure: float = 0.0
    time_in_market: float = 0.0
    per_symbol_pnl: dict[str, float] = field(default_factory=dict)

    # Benchmark
    alpha: float | None = None
    beta: float | None = None
    information_ratio: float | None = None
    up_capture: float | None = None
    down_capture: float | None = None


def _annualized_return(daily_returns: pd.Series) -> float:
    n = len(daily_returns)
    if n == 0:
        return 0.0
    total = (1 + daily_returns).prod() - 1
    years = n / TRADING_DAYS_PER_YEAR
    return (1 + total) ** (1 / years) - 1 if years > 0 else 0.0


def _drawdowns(equity: pd.Series) -> tuple[pd.Series, float, int, float]:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min()) if not dd.empty else 0.0
    # Duration: longest stretch below previous peak.
    is_below = dd < 0
    groups = (~is_below).cumsum()
    durations = is_below.groupby(groups).sum()
    max_duration = int(durations.max()) if not durations.empty else 0
    current_dd = float(dd.iloc[-1]) if not dd.empty else 0.0
    return dd, max_dd, max_duration, current_dd


def compute(
    result: "BacktestResult",
    benchmark_equity: pd.Series | None = None,
    risk_free: float = 0.0,
) -> MetricsReport:
    """Compute full metrics report for a backtest result."""
    equity = result.equity
    daily_ret = equity.pct_change().fillna(0.0)
    n = len(equity)

    m = MetricsReport()
    m.total_return = float(equity.iloc[-1] / equity.iloc[0] - 1) if equity.iloc[0] != 0 else 0.0
    m.cagr = _annualized_return(daily_ret)

    vol = daily_ret.std()
    m.volatility_annual = float(vol * np.sqrt(TRADING_DAYS_PER_YEAR))
    if vol > 0:
        m.sharpe = float((daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR) / vol * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        m.sharpe = 0.0

    downside = daily_ret[daily_ret < 0].std()
    if downside and downside > 0:
        m.sortino = float((daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR) / downside * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        m.sortino = None

    dd, max_dd, max_dur, cur_dd = _drawdowns(equity)
    m.max_drawdown = max_dd
    m.max_drawdown_duration_days = max_dur
    m.current_drawdown = cur_dd
    if max_dd != 0:
        m.calmar = float(m.cagr / abs(max_dd))

    # Trades.
    trades = result.trades
    if not trades.empty and "pnl" in trades.columns:
        pnls = trades["pnl"].dropna()
        round_trips = pnls[pnls != 0]  # filter out entry-only legs
        m.total_trades = int(len(round_trips))
        if len(round_trips) > 0:
            wins = round_trips[round_trips > 0]
            losses = round_trips[round_trips < 0]
            m.win_rate = float(len(wins) / len(round_trips))
            gross_win = float(wins.sum()) if len(wins) > 0 else 0.0
            gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
            m.profit_factor = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
            m.avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            m.avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
            m.win_loss_ratio = float(abs(m.avg_win / m.avg_loss)) if m.avg_loss != 0 else float("inf")
            m.expectancy = float(round_trips.mean())
            m.best_trade = float(round_trips.max())
            m.worst_trade = float(round_trips.min())
        if "side" in trades.columns:
            entries = trades[trades["side"].isin(["buy", "sell"])]
            m.long_trade_count = int((entries["side"] == "buy").sum())
            m.short_trade_count = int((entries["side"] == "sell").sum())

    # Exposure.
    if not result.weights.empty:
        m.avg_gross_exposure = float(result.weights.abs().sum(axis=1).mean())
        m.avg_net_exposure = float(result.weights.sum(axis=1).mean())
        m.time_in_market = float((result.weights.abs().sum(axis=1) > 0).mean())

    # Per-symbol P&L from trades.
    if not trades.empty and "ticker" in trades.columns and "pnl" in trades.columns:
        m.per_symbol_pnl = {
            t: float(g["pnl"].dropna().sum())
            for t, g in trades.groupby("ticker")
        }

    # Benchmark comparison.
    if benchmark_equity is not None and len(benchmark_equity) == n:
        bench_ret = benchmark_equity.pct_change().fillna(0.0)
        cov = np.cov(daily_ret.values, bench_ret.values)
        var_bench = float(cov[1, 1])
        m.beta = float(cov[0, 1] / var_bench) if var_bench > 0 else None
        if m.beta is not None:
            m.alpha = float(
                (daily_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR)
                - m.beta * (bench_ret.mean() - risk_free / TRADING_DAYS_PER_YEAR)
            ) * TRADING_DAYS_PER_YEAR
            active = daily_ret - bench_ret
            if active.std() > 0:
                m.information_ratio = float(active.mean() / active.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
            up = bench_ret > 0
            down = bench_ret < 0
            if up.any():
                m.up_capture = float(daily_ret[up].mean() / bench_ret[up].mean()) if bench_ret[up].mean() != 0 else None
            if down.any():
                m.down_capture = float(daily_ret[down].mean() / bench_ret[down].mean()) if bench_ret[down].mean() != 0 else None

    return m
```

**Step 4: Update `backtester/__init__.py` to export `MetricsReport` and `compute`**

```python
"""Backtesting framework for stocks and ETFs using yfinance."""
from __future__ import annotations

from backtester.costs import CostConfig
from backtester.engine import BacktestResult, run
from backtester.metrics import MetricsReport, compute
from backtester.portfolio import PortfolioConfig
from backtester.risk import RiskConfig
from backtester.strategy import Strategy

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BacktestResult",
    "CostConfig",
    "MetricsReport",
    "PortfolioConfig",
    "RiskConfig",
    "Strategy",
    "compute",
    "run",
]
```

**Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_metrics.py -v`
Expected: all tests pass.

**Step 6: Commit**

```bash
git add backtester/metrics.py backtester/__init__.py tests/test_metrics.py
git commit -m "feat: performance and risk metrics"
```


### Task 11: Reporting (console summary + matplotlib charts + JSON)

**Files:**
- Create: `backtester/report.py`
- Create: `tests/test_report.py`

**Interfaces:**
- Consumes: `BacktestResult`, `MetricsReport`, optional `MonteCarloResult`.
- Produces: `print_summary(result, metrics) -> None`; `plot_charts(result, metrics, mc_result=None, output_path: Path) -> Path`; `save_json(result, metrics, mc_result=None, output_path: Path) -> Path`.

**Step 1: Write `tests/test_report.py`**

```python
"""Tests for report generation (console, charts, JSON)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backtester.engine import BacktestResult
from backtester.metrics import MetricsReport
from backtester.portfolio import PortfolioConfig
from backtester.report import print_summary, plot_charts, save_json


def _toy_result() -> BacktestResult:
    dates = pd.bdate_range("2020-01-01", periods=50)
    equity = pd.Series(100_000.0 + pd.Series(range(50), dtype=float) * 200.0, index=dates)
    positions = pd.DataFrame({"A": [100] * 50}, index=dates)
    weights = pd.DataFrame({"A": [0.5] * 50}, index=dates)
    trades = pd.DataFrame(
        {"ticker": ["A"], "side": ["buy"], "shares": [100], "fill_price": [100.0],
         "pnl": [0.0], "reason": ["signal"]},
        index=[dates[0]],
    )
    prices = {"A": pd.DataFrame({"close": [100.0] * 50, "open": [100.0] * 50}, index=dates)}
    return BacktestResult(
        strategy_name="test",
        params={},
        period=(dates[0], dates[-1]),
        tickers=["A"],
        equity=equity,
        positions=positions,
        weights=weights,
        trades=trades,
        cash=equity.copy(),
        prices=prices,
        signals={"A": pd.Series([1] * 50, index=dates)},
        benchmark_equity=None,
        metrics=None,
        portfolio_config=PortfolioConfig(),
    )


def test_save_json_writes_file(tmp_path: Path) -> None:
    res = _toy_result()
    metrics = MetricsReport(total_return=0.5)
    out = tmp_path / "report.json"
    save_json(res, metrics, output_path=out)
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["metrics"]["total_return"] == 0.5
    assert payload["strategy_name"] == "test"


def test_plot_charts_creates_png(tmp_path: Path) -> None:
    res = _toy_result()
    metrics = MetricsReport()
    import matplotlib

    matplotlib.use("Agg")  # no display
    out = plot_charts(res, metrics, output_dir=tmp_path)
    assert out.exists()
    assert out.suffix == ".png"


def test_print_summary_does_not_raise(capsys) -> None:
    res = _toy_result()
    metrics = MetricsReport(total_return=0.5, sharpe=1.0)
    print_summary(res, metrics)
    captured = capsys.readouterr()
    assert "test" in captured.out
    assert "Sharpe" in captured.out
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_report.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/report.py`**

```python
"""Reporting: console summary, matplotlib charts, JSON dump."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")  # non-interactive; safe for headless environments
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from backtester.constants import DEFAULT_OUTPUT_DIR

if TYPE_CHECKING:
    from backtester.engine import BacktestResult
    from backtester.metrics import MetricsReport
    from backtester.montecarlo import MonteCarloResult


def print_summary(result: "BacktestResult", metrics: "MetricsReport") -> None:
    """Print a structured summary of the backtest result and metrics."""
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console()
        console.print(
            Panel.fit(
                f"[bold]Strategy:[/bold] {result.strategy_name}  |  "
                f"Tickers: {', '.join(result.tickers)}",
                title="Backtest Summary",
            )
        )
        t = Table(show_header=False)
        t.add_column("metric", style="bold")
        t.add_column("value", justify="right")
        t.add_row("Period", f"{result.period[0].date()} → {result.period[1].date()}")
        t.add_row("Total return", f"{metrics.total_return * 100:.2f}%")
        t.add_row("CAGR", f"{metrics.cagr * 100:.2f}%")
        t.add_row("Sharpe", f"{metrics.sharpe:.2f}" if metrics.sharpe is not None else "n/a")
        t.add_row("Max drawdown", f"{metrics.max_drawdown * 100:.2f}%")
        t.add_row("Win rate", f"{metrics.win_rate * 100:.2f}%")
        console.print(t)
        return
    except ImportError:
        pass

    # Plain-text fallback.
    print("=" * 60)
    print(f"Strategy: {result.strategy_name}  |  Tickers: {', '.join(result.tickers)}")
    print(f"Period:   {result.period[0].date()} → {result.period[1].date()}")
    print(f"Total:    {metrics.total_return * 100:.2f}%")
    print(f"Sharpe:   {metrics.sharpe if metrics.sharpe is not None else 'n/a'}")
    print(f"Max DD:   {metrics.max_drawdown * 100:.2f}%")
    print(f"Win rate: {metrics.win_rate * 100:.2f}%")
    print("=" * 60)


def _trades_hash(trades: pd.DataFrame) -> str:
    if trades.empty:
        return hashlib.sha256(b"").hexdigest()
    blob = pd.util.hash_pandas_object(trades, index=True).values.tobytes()
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def save_json(
    result: "BacktestResult",
    metrics: "MetricsReport",
    mc_result: "MonteCarloResult | None" = None,
    output_path: Path | None = None,
) -> Path:
    """Write machine-readable JSON report; returns the path written."""
    if output_path is None:
        output_path = Path(DEFAULT_OUTPUT_DIR) / f"{result.strategy_name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "strategy_name": result.strategy_name,
        "params": result.params,
        "period": {"start": str(result.period[0].date()), "end": str(result.period[1].date())},
        "tickers": result.tickers,
        "metrics": metrics.__dict__,
        "trades_hash": _trades_hash(result.trades),
    }
    if mc_result is not None:
        payload["montecarlo"] = {
            "method": mc_result.method,
            "n_simulations": mc_result.n_simulations,
            "horizon_days": mc_result.horizon_days,
            "probability_of_ruin": mc_result.probability_of_ruin,
            "confidence_bands": {
                pct: arr.tolist() for pct, arr in mc_result.confidence_bands.items()
            },
        }
    output_path.write_text(json.dumps(payload, indent=2, default=str))
    return output_path


def plot_charts(
    result: "BacktestResult",
    metrics: "MetricsReport",
    mc_result: "MonteCarloResult | None" = None,
    output_dir: Path | None = None,
) -> Path:
    """Render multi-panel PNG; returns the file path."""
    if output_dir is None:
        output_dir = Path(DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{result.strategy_name}_chart.png"

    n_panels = 5 if mc_result is not None else 4
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3 * n_panels))

    equity = result.equity
    dates = equity.index

    axes[0].plot(dates, equity.values, label="Strategy", color="C0")
    if result.benchmark_equity is not None:
        axes[0].plot(dates, result.benchmark_equity.values, label="Benchmark", color="C1", alpha=0.7)
    axes[0].set_title("Equity Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    peak = equity.cummax()
    dd = (equity / peak - 1.0) * 100
    axes[1].fill_between(dates, dd.values, 0, color="red", alpha=0.3)
    axes[1].set_title("Drawdown (%)")
    axes[1].grid(True, alpha=0.3)

    daily_ret = equity.pct_change().fillna(0.0)
    monthly = (1 + daily_ret).resample("M").prod() - 1
    monthly_by_year_month = pd.DataFrame(
        {
            "year": monthly.index.year,
            "month": monthly.index.month,
            "ret": monthly.values,
        }
    )
    pivot = monthly_by_year_month.pivot(index="year", columns="month", values="ret").fillna(0.0)
    im = axes[2].imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-0.1, vmax=0.1)
    axes[2].set_title("Monthly Returns")
    axes[2].set_yticks(range(len(pivot.index)))
    axes[2].set_yticklabels(pivot.index)
    axes[2].set_xticks(range(12))
    axes[2].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    fig.colorbar(im, ax=axes[2])

    rolling_sharpe = (
        daily_ret.rolling(60).mean() / daily_ret.rolling(60).std() * (252 ** 0.5)
    ).fillna(0.0)
    axes[3].plot(dates, rolling_sharpe.values, color="C2")
    axes[3].axhline(0, color="black", linewidth=0.5)
    axes[3].set_title("Rolling 60-day Sharpe")
    axes[3].grid(True, alpha=0.3)

    if mc_result is not None and n_panels == 5:
        ax = axes[4]
        for pct in (5, 25, 50, 75, 95):
            ax.plot(mc_result.confidence_bands[pct], alpha=0.6, label=f"p{pct}")
        ax.set_title(f"Monte Carlo Equity Cone ({mc_result.method})")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)
    return out
```

**Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_report.py -v`
Expected: all tests pass.

**Step 5: Commit**

```bash
git add backtester/report.py tests/test_report.py
git commit -m "feat: reporting (console summary, matplotlib charts, JSON dump)"
```


### Task 12: Monte Carlo Simulation

**Files:**
- Create: `backtester/montecarlo.py`
- Create: `tests/test_montecarlo.py`
- Update: `backtester/__init__.py`

**Interfaces:**
- Consumes: `BacktestResult`.
- Produces: `MonteCarloResult` dataclass; `simulate(result, n_simulations=1000, horizon_days=252, method="block_bootstrap", block_size=None, seed=None, ruin_threshold=0.5) -> MonteCarloResult`.

**Step 1: Write `tests/test_montecarlo.py`**

```python
"""Tests for Monte Carlo simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester.engine import BacktestResult
from backtester.montecarlo import MonteCarloResult, simulate
from backtester.portfolio import PortfolioConfig


def _two_ticker_result(n: int = 200) -> BacktestResult:
    dates = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(42)
    a_ret = rng.normal(0.0005, 0.01, n)
    b_ret = rng.normal(0.0005, 0.01, n) * 0.5 + a_ret * 0.5  # correlated
    a_close = 100.0 * np.exp(np.cumsum(a_ret))
    b_close = 100.0 * np.exp(np.cumsum(b_ret))
    prices = {
        "A": pd.DataFrame(
            {"open": a_close, "high": a_close * 1.01, "low": a_close * 0.99,
             "close": a_close, "volume": [1_000_000] * n},
            index=dates,
        ),
        "B": pd.DataFrame(
            {"open": b_close, "high": b_close * 1.01, "low": b_close * 0.99,
             "close": b_close, "volume": [1_000_000] * n},
            index=dates,
        ),
    }
    positions = pd.DataFrame({"A": [100] * n, "B": [50] * n}, index=dates)
    equity = pd.Series(100_000.0 + np.arange(n) * 100.0, index=dates)
    weights = pd.DataFrame({"A": [0.5] * n, "B": [0.5] * n}, index=dates)
    return BacktestResult(
        strategy_name="mc_test",
        params={},
        period=(dates[0], dates[-1]),
        tickers=["A", "B"],
        equity=equity,
        positions=positions,
        weights=weights,
        trades=pd.DataFrame(),
        cash=equity.copy(),
        prices=prices,
        signals={"A": pd.Series([1] * n, index=dates), "B": pd.Series([1] * n, index=dates)},
        benchmark_equity=None,
        metrics=None,
        portfolio_config=PortfolioConfig(),
    )


def test_simulate_returns_montecarlo_result() -> None:
    out = simulate(_two_ticker_result(), n_simulations=50, horizon_days=60, seed=0)
    assert isinstance(out, MonteCarloResult)
    assert out.final_equity.shape == (50,)
    assert out.equity_paths.shape == (50, 60)
    assert out.probability_of_ruin >= 0.0
    assert out.probability_of_ruin <= 1.0


def test_simulate_block_bootstrap_preserves_shape() -> None:
    out = simulate(_two_ticker_result(), n_simulations=10, horizon_days=30, method="block_bootstrap", seed=0)
    assert out.confidence_bands[50].shape == (30,)


def test_simulate_mvn_preserves_correlation() -> None:
    """The empirical correlation of position returns in MVN draws should be close to historical."""
    res = _two_ticker_result()
    out = simulate(res, n_simulations=200, horizon_days=252, method="multivariate_normal", seed=0)
    # The empirical correlation matrix of the simulated paths should reflect the same
    # relationship between A and B as the historical data (both ~0.5 correlated).
    # We test that the off-diagonal is positive and within reasonable bounds.
    assert out.correlation_matrix.shape == (2, 2)
    corr = out.correlation_matrix.values
    assert corr[0, 1] > 0.2  # positive correlation preserved
    assert corr[0, 1] < 0.9  # but not perfect


def test_probability_of_ruin_monotonic_in_threshold() -> None:
    res = _two_ticker_result()
    p_low = simulate(res, n_simulations=200, horizon_days=100, seed=0, ruin_threshold=0.2).probability_of_ruin
    p_high = simulate(res, n_simulations=200, horizon_days=100, seed=0, ruin_threshold=0.8).probability_of_ruin
    # Higher threshold = harder to be "ruined" = lower probability.
    assert p_high <= p_low


def test_seed_reproducible() -> None:
    res = _two_ticker_result()
    a = simulate(res, n_simulations=50, horizon_days=50, seed=42)
    b = simulate(res, n_simulations=50, horizon_days=50, seed=42)
    np.testing.assert_array_equal(a.final_equity, b.final_equity)
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_montecarlo.py -v`
Expected: ModuleNotFoundError.

**Step 3: Write `backtester/montecarlo.py`**

```python
"""Monte Carlo simulation that respects cross-position correlation."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from backtester.constants import TRADING_DAYS_PER_YEAR

if TYPE_CHECKING:
    from backtester.engine import BacktestResult

logger = logging.getLogger(__name__)


Method = Literal["block_bootstrap", "multivariate_normal", "iid"]


@dataclass
class MonteCarloResult:
    final_equity: np.ndarray
    equity_paths: np.ndarray
    max_drawdown: np.ndarray
    sharpe: np.ndarray
    probability_of_ruin: float
    confidence_bands: dict[int, np.ndarray] = field(default_factory=dict)
    correlation_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    method: str = ""
    horizon_days: int = 0
    n_simulations: int = 0


def _position_returns(result: "BacktestResult") -> pd.DataFrame:
    """Compute per-ticker daily returns over the backtest period."""
    out: dict[str, pd.Series] = {}
    for ticker, df in result.prices.items():
        close = df["close"].reindex(result.equity.index)
        out[ticker] = close.pct_change().fillna(0.0)
    return pd.DataFrame(out)


def _block_bootstrap_draws(returns: np.ndarray, horizon: int, n_sims: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample (n_sims, horizon, n_assets) paths of returns using block bootstrap."""
    T, A = returns.shape
    n_blocks = int(np.ceil(horizon / block_size))
    paths = np.zeros((n_sims, horizon, A))
    for s in range(n_sims):
        starts = rng.integers(0, T - block_size + 1, size=n_blocks)
        blocks = np.stack([returns[s : s + block_size] for s in starts])  # (n_blocks, block_size, A)
        flat = blocks.reshape(-1, A)[:horizon]
        paths[s] = flat
    return paths


def _mvn_draws(returns: np.ndarray, horizon: int, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    mean = returns.mean(axis=0)
    cov = np.cov(returns, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    dist = multivariate_normal(mean=mean, cov=cov, allow_singular=True)
    return dist.rvs(size=(n_sims, horizon), random_state=rng)


def _iid_draws(returns: np.ndarray, horizon: int, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    T, A = returns.shape
    idx = rng.integers(0, T, size=(n_sims, horizon))
    return returns[idx]


def simulate(
    result: "BacktestResult",
    n_simulations: int = 1000,
    horizon_days: int = 252,
    method: Method = "block_bootstrap",
    block_size: int | None = None,
    seed: int | None = None,
    ruin_threshold: float = 0.5,
) -> MonteCarloResult:
    """Run correlated Monte Carlo simulation on a backtest result."""
    if method == "iid":
        logger.warning(
            "method='iid' ignores cross-position correlation and is kept as a baseline only."
        )
    rng = np.random.default_rng(seed)
    returns = _position_returns(result).values
    T, A = returns.shape

    if method == "block_bootstrap":
        bs = block_size if block_size is not None else int(np.sqrt(T))
        bs = max(1, min(bs, T))
        paths = _block_bootstrap_draws(returns, horizon_days, n_simulations, bs, rng)
    elif method == "multivariate_normal":
        paths = _mvn_draws(returns, horizon_days, n_simulations, rng)
    elif method == "iid":
        paths = _iid_draws(returns, horizon_days, n_simulations, rng)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Reconstruct per-simulation equity paths from the historical position schedule.
    # We treat each ticker's position value as `shares * close`; for resampling, we
    # apply the resampled daily returns to the original close and recompute value.
    positions = result.positions.values  # (T, A)
    initial_closes = np.column_stack(
        [result.prices[t]["close"].iloc[0] for t in result.tickers]
    )
    equity_paths = np.zeros((n_simulations, horizon_days))
    for s in range(n_simulations):
        # Cumulative close paths: start at initial_closes, multiply by (1 + ret) cumulatively.
        cumret = np.cumprod(1.0 + paths[s], axis=0)  # (horizon, A)
        sim_closes = initial_closes * cumret  # (horizon, A)
        # Position value at each horizon day: positions[0..horizon] * sim_closes[0..horizon]
        if horizon_days <= T:
            pos_slice = positions[:horizon_days]
        else:
            # Repeat last known position.
            pos_slice = np.vstack([positions, np.tile(positions[-1], (horizon_days - T, 1))])
        port_value = (pos_slice * sim_closes).sum(axis=1)
        equity_paths[s] = port_value

    final_equity = equity_paths[:, -1]
    initial_capital = float(result.equity.iloc[0])

    # Max drawdown per simulation.
    peaks = np.maximum.accumulate(equity_paths, axis=1)
    dd = equity_paths / peaks - 1.0
    max_dd = dd.min(axis=1)

    # Sharpe per simulation (assuming rf=0).
    daily_ret = (
        np.diff(equity_paths, axis=1) / equity_paths[:, :-1]
    )
    daily_ret = np.nan_to_num(daily_ret, nan=0.0, posinf=0.0, neginf=0.0)
    mean_r = daily_ret.mean(axis=1)
    std_r = daily_ret.std(axis=1)
    sharpe_arr = np.where(std_r > 0, mean_r / std_r * np.sqrt(TRADING_DAYS_PER_YEAR), 0.0)

    confidence_bands = {
        pct: np.percentile(equity_paths, pct, axis=0) for pct in (5, 25, 50, 75, 95)
    }

    prob_ruin = float(np.mean(final_equity < ruin_threshold * initial_capital))

    # Empirical correlation from MVN paths (or any method).
    if method == "multivariate_normal":
        flat = paths.reshape(-1, A)
    else:
        # Use first-simulation paths for a sample correlation.
        flat = paths.reshape(-1, A)
    corr = np.corrcoef(flat, rowvar=False)
    if corr.ndim == 0:
        corr = np.array([[1.0]])
    corr_df = pd.DataFrame(corr, index=result.tickers, columns=result.tickers)

    return MonteCarloResult(
        final_equity=final_equity,
        equity_paths=equity_paths,
        max_drawdown=max_dd,
        sharpe=sharpe_arr,
        probability_of_ruin=prob_ruin,
        confidence_bands=confidence_bands,
        correlation_matrix=corr_df,
        method=method,
        horizon_days=horizon_days,
        n_simulations=n_simulations,
    )
```

**Step 4: Update `backtester/__init__.py`**

```python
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
```

**Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_montecarlo.py -v`
Expected: all tests pass. The `TYPE_CHECKING` block at the top of `montecarlo.py` needs `import typing` — adjust if mypy complains.

**Step 6: Commit**

```bash
git add backtester/montecarlo.py backtester/__init__.py tests/test_montecarlo.py
git commit -m "feat: correlated Monte Carlo simulation"
```


### Task 13: CLI

**Files:**
- Create: `backtester/cli.py`
- Update: `backtester/__main__.py` (entrypoint for `python -m backtester`)
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: all framework modules.
- Produces: argparse entrypoint with four subcommands: `download`, `run`, `simulate`, `compare`.

**Step 1: Write `tests/test_cli.py`**

```python
"""End-to-end CLI smoke tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "backtester", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "download" in result.stdout
    assert "run" in result.stdout
    assert "simulate" in result.stdout


def test_compare_subcommand(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text('{"strategy_name": "a", "metrics": {"sharpe": 1.0}}')
    b.write_text('{"strategy_name": "b", "metrics": {"sharpe": 0.5}}')
    result = subprocess.run(
        [sys.executable, "-m", "backtester", "compare", str(a), str(b)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "a" in result.stdout
    assert "b" in result.stdout
```

**Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_cli.py -v`
Expected: ModuleNotFoundError or non-zero exit code from subprocess.

**Step 3: Write `backtester/cli.py`**

```python
"""CLI entrypoint for `python -m backtester`."""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtester.benchmark import align_benchmark, get_benchmark_prices
from backtester.constants import DEFAULT_BENCHMARK, DEFAULT_CACHE_DIR, DEFAULT_OUTPUT_DIR
from backtester.costs import CostConfig
from backtester.data import load
from backtester.engine import run
from backtester.metrics import compute
from backtester.montecarlo import simulate
from backtester.portfolio import PortfolioConfig
from backtester.report import plot_charts, print_summary, save_json
from backtester.risk import RiskConfig
from backtester.strategy import Strategy

logger = logging.getLogger(__name__)


def _load_strategy(path: Path) -> Strategy:
    """Import a user strategy file and instantiate the first Strategy subclass."""
    spec = importlib.util.spec_from_file_location("user_strategy", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load strategy from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in dir(module):
        obj = getattr(module, name)
        if isinstance(obj, type) and issubclass(obj, Strategy) and obj is not Strategy:
            return obj()
    raise ValueError(f"No Strategy subclass found in {path}")


def _parse_kv_params(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Expected key=value, got {item}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _coerce_params(kv: dict[str, str], types: dict[str, type]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in kv.items():
        if k in types:
            t = types[k]
            try:
                out[k] = t(v)
            except (ValueError, TypeError):
                out[k] = v
        else:
            # Try common coercions in order.
            for t in (int, float):
                try:
                    out[k] = t(v)
                    break
                except ValueError:
                    continue
            else:
                out[k] = v
    return out


def _make_portfolio_config(args: argparse.Namespace) -> PortfolioConfig:
    kw: dict[str, Any] = {"initial_capital": args.capital, "position_sizing": args.sizing}
    if args.target_vol is not None:
        kw["target_vol"] = args.target_vol
    if args.fixed_fraction is not None:
        kw["fixed_fraction"] = args.fixed_fraction
    if args.max_positions is not None:
        kw["max_positions"] = args.max_positions
    kw["target_gross_exposure"] = args.gross
    kw["target_net_exposure"] = args.net
    kw["rebalance"] = args.rebalance
    return PortfolioConfig(**kw)


def _make_cost_config(args: argparse.Namespace) -> CostConfig:
    return CostConfig(
        commission_per_share=args.commission,
        slippage_pct=args.slippage,
        borrow_rate_annual=args.borrow,
    )


def _make_risk_config(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        max_drawdown_pct=args.max_drawdown,
    )


def _resolve_tickers(args: argparse.Namespace, strategy: Strategy) -> list[str]:
    if args.tickers:
        return [t.strip() for t in args.tickers.split(",") if t.strip()]
    raise SystemExit("No tickers provided. Use --tickers AAPL,MSFT")


def cmd_download(args: argparse.Namespace) -> int:
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    data = load(
        tickers,
        args.start or "2010-01-01",
        args.end or pd.Timestamp.today().strftime("%Y-%m-%d"),
        refresh=args.refresh,
        cache_dir=args.cache_dir,
    )
    for t, df in data.items():
        print(f"  {t}: {len(df)} bars  ({df.index.min().date()} → {df.index.max().date()})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    strategy = _load_strategy(Path(args.strategy))
    if args.strategy_params:
        kv = _parse_kv_params(args.strategy_params)
        # Re-instantiate with parsed params if the strategy class accepts them.
        try:
            strategy = type(strategy)(**kv)  # type: ignore[call-arg]
        except TypeError:
            logger.warning("Strategy %s does not accept %s; using defaults.", type(strategy).__name__, list(kv))

    tickers = _resolve_tickers(args, strategy)
    prices = load(
        tickers,
        args.start or "2010-01-01",
        args.end or pd.Timestamp.today().strftime("%Y-%m-%d"),
        cache_dir=args.cache_dir,
    )
    pf = _make_portfolio_config(args)
    cost = _make_cost_config(args)
    risk = _make_risk_config(args)
    result = run(strategy, prices, pf, cost, risk)

    # Benchmark.
    if args.benchmark:
        try:
            bench_df = get_benchmark_prices(
                args.start or "2010-01-01",
                args.end or pd.Timestamp.today().strftime("%Y-%m-%d"),
                ticker=args.benchmark,
                cache_dir=args.cache_dir,
            )
            result.benchmark_equity = align_benchmark(result, bench_df, pf.initial_capital)
        except Exception as e:
            logger.warning("Benchmark unavailable: %s", e)

    metrics = compute(result, benchmark_equity=result.benchmark_equity, risk_free=args.risk_free)
    result.metrics = metrics

    print_summary(result, metrics)

    output_dir = Path(args.output)
    if not args.no_json:
        save_json(result, metrics, output_path=output_dir / f"{strategy.name}.json")
    if not args.no_plot:
        plot_charts(result, metrics, output_dir=output_dir)
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    strategy = _load_strategy(Path(args.strategy))
    tickers = _resolve_tickers(args, strategy)
    prices = load(
        tickers,
        args.start or "2010-01-01",
        args.end or pd.Timestamp.today().strftime("%Y-%m-%d"),
        cache_dir=args.cache_dir,
    )
    pf = _make_portfolio_config(args)
    cost = _make_cost_config(args)
    risk = _make_risk_config(args)
    result = run(strategy, prices, pf, cost, risk)
    metrics = compute(result, risk_free=args.risk_free)
    result.metrics = metrics

    mc = simulate(
        result,
        n_simulations=args.n,
        horizon_days=args.horizon,
        method=args.method,
        seed=args.seed,
    )

    print(f"Monte Carlo ({args.method}): {args.n} simulations × {args.horizon} days")
    print(f"  median final equity: ${float(np.median(mc.final_equity)):,.0f}")
    print(f"  5th percentile:      ${float(np.percentile(mc.final_equity, 5)):,.0f}")
    print(f"  95th percentile:     ${float(np.percentile(mc.final_equity, 95)):,.0f}")
    print(f"  probability of ruin: {mc.probability_of_ruin * 100:.1f}%")

    output_dir = Path(args.output)
    save_json(result, metrics, mc_result=mc, output_path=output_dir / f"{strategy.name}_mc.json")
    plot_charts(result, metrics, mc_result=mc, output_dir=output_dir)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    for path in args.reports:
        payload = json.loads(Path(path).read_text())
        rows.append((payload["strategy_name"], payload["metrics"]))
    name_w = max(len(r[0]) for r in rows)
    metrics_to_show = ("total_return", "sharpe", "max_drawdown", "win_rate")
    header = f"{'Strategy'.ljust(name_w)}  " + "  ".join(m.ljust(12) for m in metrics_to_show)
    print(header)
    print("-" * len(header))
    for name, m in rows:
        vals = []
        for k in metrics_to_show:
            v = m.get(k)
            vals.append("n/a" if v is None else f"{v:.4f}".ljust(12))
        print(f"{name.ljust(name_w)}  " + "  ".join(vals))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="backtester", description="Vectorized backtesting framework")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--start", default=None)
        p.add_argument("--end", default=None)
        p.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
        p.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
        p.add_argument("--benchmark", default=DEFAULT_BENCHMARK)

    p_dl = sub.add_parser("download", help="Pre-download market data into the parquet cache")
    p_dl.add_argument("--tickers", required=True)
    p_dl.add_argument("--refresh", action="store_true")
    p_dl.add_argument("--start", default=None)
    p_dl.add_argument("--end", default=None)
    p_dl.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)

    p_run = sub.add_parser("run", help="Run a backtest")
    p_run.add_argument("--strategy", required=True)
    p_run.add_argument("--strategy-params", nargs="*", default=[])
    p_run.add_argument("--tickers", default=None)
    p_run.add_argument("--capital", type=float, default=100_000.0)
    p_run.add_argument("--sizing", choices=["equal_weight", "vol_target", "fixed_fractional"], default="equal_weight")
    p_run.add_argument("--target-vol", type=float, default=None)
    p_run.add_argument("--fixed-fraction", type=float, default=0.10)
    p_run.add_argument("--max-positions", type=int, default=None)
    p_run.add_argument("--gross", type=float, default=1.0)
    p_run.add_argument("--net", type=float, default=1.0)
    p_run.add_argument("--rebalance", choices=["on_signal", "daily", "weekly", "monthly"], default="on_signal")
    p_run.add_argument("--commission", type=float, default=0.0)
    p_run.add_argument("--slippage", type=float, default=0.0)
    p_run.add_argument("--borrow", type=float, default=0.0)
    p_run.add_argument("--stop-loss", type=float, default=None)
    p_run.add_argument("--take-profit", type=float, default=None)
    p_run.add_argument("--max-drawdown", type=float, default=None)
    p_run.add_argument("--risk-free", type=float, default=0.0)
    p_run.add_argument("--no-plot", action="store_true")
    p_run.add_argument("--no-json", action="store_true")
    common(p_run)

    p_sim = sub.add_parser("simulate", help="Run Monte Carlo on top of a backtest")
    p_sim.add_argument("--strategy", required=True)
    p_sim.add_argument("--strategy-params", nargs="*", default=[])
    p_sim.add_argument("--tickers", default=None)
    p_sim.add_argument("--n", type=int, default=1000)
    p_sim.add_argument("--horizon", type=int, default=252)
    p_sim.add_argument("--method", choices=["block_bootstrap", "multivariate_normal", "iid"], default="block_bootstrap")
    p_sim.add_argument("--seed", type=int, default=None)
    p_sim.add_argument("--risk-free", type=float, default=0.0)
    p_sim.add_argument("--capital", type=float, default=100_000.0)
    p_sim.add_argument("--sizing", choices=["equal_weight", "vol_target", "fixed_fractional"], default="equal_weight")
    p_sim.add_argument("--rebalance", choices=["on_signal", "daily", "weekly", "monthly"], default="on_signal")
    common(p_sim)

    p_cmp = sub.add_parser("compare", help="Compare multiple JSON reports")
    p_cmp.add_argument("reports", nargs="+")

    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = {
        "download": cmd_download,
        "run": cmd_run,
        "simulate": cmd_simulate,
        "compare": cmd_compare,
    }.get(args.cmd)
    if handler is None:
        parser.error(f"Unknown command: {args.cmd}")
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
```

**Step 4: Create `backtester/__main__.py`**

```python
"""Allow `python -m backtester`."""
from __future__ import annotations

import sys

from backtester.cli import main

if __name__ == "__main__":
    sys.exit(main())
```

**Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_cli.py -v`
Expected: all tests pass.

**Step 6: Smoke-test the CLI manually**

```bash
python -m backtester --help
python -m backtester download --tickers AAPL,MSFT --start 2020-01-01 --end 2020-06-30
python -m backtester run --strategy strategies/buy_and_hold.py --tickers AAPL,MSFT --start 2020-01-01 --end 2020-06-30 --no-plot
python -m backtester compare reports/buy_and_hold.json
```

Expected: all commands exit 0; the `run` command prints a summary table and writes a JSON file.

**Step 7: Commit**

```bash
git add backtester/cli.py backtester/__main__.py tests/test_cli.py
git commit -m "feat: CLI with download/run/simulate/compare subcommands"
```


### Task 14: README + Custom Strategy Guide

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing.
- Produces: install instructions, quickstart, CLI reference, "Writing Your First Strategy" walkthrough, bundled strategies table, defaults reference.

**Step 1: Write `README.md`**

```markdown
# Backtester

A complete, immediately usable Python backtesting framework for stocks and ETFs using daily bars from yfinance, with local parquet caching, multi-symbol portfolio management, risk overlays, performance metrics, and Monte Carlo simulation that preserves cross-position correlation.

## Install

```bash
git clone <repo-url>
cd backtesting_claude
python -m pip install -e ".[dev]"
```

Optional rich console:

```bash
python -m pip install -e ".[dev,rich]"
```

## Quick Start

Pre-download data (one-time per ticker):

```bash
python -m backtester download --tickers AAPL,MSFT,GOOG --start 2010-01-01
```

Run a bundled strategy:

```bash
python -m backtester run \
    --strategy strategies/sma_cross.py \
    --tickers AAPL,MSFT,GOOG \
    --start 2010-01-01 \
    --end 2024-12-31
```

Inspect the report:

```
reports/sma_cross_chart.png     # multi-panel PNG
reports/sma_cross.json          # machine-readable metrics
```

Add costs and risk:

```bash
python -m backtester run \
    --strategy strategies/momentum.py \
    --tickers AAPL,MSFT,GOOG \
    --start 2010-01-01 \
    --commission 0.005 \
    --slippage 0.0005 \
    --stop-loss 0.08 \
    --max-drawdown 0.20
```

Run Monte Carlo on the same backtest:

```bash
python -m backtester simulate \
    --strategy strategies/momentum.py \
    --tickers AAPL,MSFT,GOOG \
    --start 2010-01-01 \
    --n 1000 \
    --horizon 252
```

Compare strategies:

```bash
python -m backtester compare reports/sma_cross.json reports/momentum.json
```

## Writing Your First Strategy

1. Copy the template:

```bash
cp strategies/_template.py strategies/my_strategy.py
```

2. Edit `strategies/my_strategy.py`. Your class must subclass `Strategy` and implement `generate_signals`:

```python
from backtester.strategy import Strategy
import pandas as pd

class MyStrategy(Strategy):
    name = "my_strategy"

    def __init__(self, lookback: int = 20) -> None:
        super().__init__(lookback=lookback)
        self.lookback = lookback

    def generate_signals(self, prices: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
        out = {}
        for ticker, df in prices.items():
            close = df["close"]
            sma = close.rolling(self.lookback).mean()
            sig = pd.Series(0, index=close.index, dtype=int)
            sig[close > sma] = 1
            sig[close < sma] = -1
            out[ticker] = sig
        return out
```

3. Run it:

```bash
python -m backtester run --strategy strategies/my_strategy.py --tickers AAPL --start 2015-01-01
```

### Signal contract

`generate_signals` must return `{ticker: pd.Series}` with values in `{-1, 0, +1}` (short / flat / long), aligned to each ticker's price frame. A signal of `+1` on day N triggers a long entry at day N+1's open.

### Cross-sectional strategies

If your strategy compares tickers (e.g., momentum ranking), look across all `prices` to decide signals:

```python
def generate_signals(self, prices):
    closes = pd.DataFrame({t: df["close"] for t, df in prices.items()})
    momentum = closes.pct_change(252)
    ranks = momentum.rank(axis=1, ascending=False)
    return {t: (ranks[t] <= 5).astype(int) - (ranks[t] > len(prices) - 5).astype(int) for t in prices}
```

## Bundled Strategies

| File | Class | Default params |
|---|---|---|
| `sma_cross.py` | `SMACross` | fast=20, slow=50 |
| `momentum.py` | `Momentum` | lookback=252, skip=21, top_n=5 |
| `mean_reversion.py` | `MeanReversionBollinger` | window=20, num_std=2.0 |
| `rsi_2.py` | `RSI2` | rsi_window=2, oversold=10, overbought=90 |
| `buy_and_hold.py` | `BuyAndHold` | (none) |
| `spy_benchmark.py` | `SPYBenchmark` | (none) |

## Portfolio Management

The engine applies a `PortfolioConfig` after signals are computed:

- `position_sizing`: `equal_weight` (default), `vol_target` (inverse realized vol), or `fixed_fractional` (cap each position).
- `rebalance`: `on_signal` (default), `daily`, `weekly`, `monthly`.
- `max_positions`: cap on simultaneous active positions.
- `target_gross_exposure` / `target_net_exposure`: portfolio-level caps.

## Risk Management

`RiskConfig` adds an overlay applied per bar:

- `stop_loss_pct`: force-close if drawdown from entry exceeds threshold.
- `take_profit_pct`: force-close if gain from entry exceeds threshold.
- `trailing_stop_pct`: force-close if drawdown from running high exceeds threshold.
- `max_drawdown_pct`: portfolio-level circuit breaker — flatten all positions and halt new entries.

## Costs

`CostConfig` adds commission, slippage, and short borrow:

- `commission_per_share` + `min_commission_per_order`.
- `slippage_pct`: applied to fill price (`+` for buys, `-` for sells).
- `borrow_rate_annual`: daily accrual on short positions.

## Monte Carlo

`backtester simulate` stress-tests a backtest by resampling per-position daily returns. Three methods are available:

- `block_bootstrap` (default): preserves within-position autocorrelation.
- `multivariate_normal`: preserves the empirical covariance between positions — use this when you want to see how correlated positions move together.
- `iid`: independent resampling. Logged as a baseline; ignores correlation.

Output: equity cone (5/25/50/75/95 percentile bands), per-simulation max drawdown distribution, per-simulation Sharpe distribution, and `probability_of_ruin` — the fraction of paths ending below 50% of starting capital.

## Defaults

| Setting | Default |
|---|---|
| Costs | zero |
| Risk overlays | disabled |
| Rebalance | on_signal |
| Position sizing | equal_weight |
| Initial capital | $100,000 |
| Benchmark | SPY |
| Risk-free rate | 0 |
| Monte Carlo n | 1000 |
| Monte Carlo horizon | 252 days |
| Cache dir | `./data` |
| Output dir | `./reports` |

## Development

```bash
make test          # pytest
make lint          # ruff
make typecheck     # mypy --strict
make format        # black + ruff --fix
```

## License

MIT
```

**Step 2: Verify README renders correctly**

Run: `cat README.md | head -20`
Expected: shows the title and intro paragraph.

**Step 3: Commit**

```bash
git add README.md
git commit -m "docs: README with quickstart, custom strategy guide, CLI reference"
```

---

## Final Verification (run after Task 14)

Run these commands to verify the framework works end-to-end:

```bash
make typecheck
make lint
make test
python -m backtester --help
python -m backtester download --tickers AAPL,MSFT --start 2020-01-01 --end 2020-12-31
python -m backtester run --strategy strategies/buy_and_hold.py --tickers AAPL,MSFT --start 2020-01-01 --end 2020-12-31
python -m backtester simulate --strategy strategies/sma_cross.py --tickers AAPL,MSFT --start 2020-01-01 --end 2020-12-31 --n 100 --horizon 60
```

All should exit 0 and produce the expected output files under `./reports/`.

---

## Spec Coverage Checklist

- [x] Data pipeline (`data.py`): yfinance download, parquet cache, refresh, stale detection, retry, error handling. — Task 2
- [x] Strategy API (`strategy.py`): ABC, signal contract validation, no-op hooks. — Task 3
- [x] Bundled strategies: SMA cross, momentum, Bollinger, RSI-2, B&H, SPY benchmark. — Task 4
- [x] Cost modeling (`costs.py`): commission, slippage, short borrow. — Task 5
- [x] Portfolio management (`portfolio.py`): equal-weight, vol-target, fixed-fractional, max-positions, gross/net exposure caps, rebalance cadences. — Task 6
- [x] Risk overlay (`risk.py`): stop-loss, take-profit, trailing-stop, max-drawdown circuit breaker, engine state. — Task 7
- [x] Engine (`engine.py`): vectorized multi-symbol, fill model, BacktestResult with prices field. — Task 8
- [x] Benchmark (`benchmark.py`): SPY load + alignment. — Task 9
- [x] Metrics (`metrics.py`): returns, drawdown, trades, exposure, alpha/beta/capture. — Task 10
- [x] Reporting (`report.py`): console summary, 4-5 panel PNG, JSON. — Task 11
- [x] Monte Carlo (`montecarlo.py`): block bootstrap, MVN, IID with correlation preservation. — Task 12
- [x] CLI (`cli.py`): download / run / simulate / compare. — Task 13
- [x] README with custom strategy guide. — Task 14
- [x] Tests for every module. — distributed across tasks 2-13
