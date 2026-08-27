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
    out = load(
        ["AAPL"], "2020-01-01", "2020-01-10",
        cache_dir=str(tmp_path),
        today=pd.Timestamp("2020-01-08"),
    )
    assert "AAPL" in out
    df = out["AAPL"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    # Sliced to the requested [start, end] window.
    assert df.index.min() >= pd.Timestamp("2020-01-01")
    assert df.index.max() <= pd.Timestamp("2020-01-10")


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


def test_yfinance_download_handles_capitalized_multiindex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real yfinance (>=0.2.31) with auto_adjust=True returns MultiIndex columns
    like ('Close', 'AAPL'). _yfinance_download must flatten and lowercase them.
    """
    from backtester import data as data_mod

    dates = pd.bdate_range("2020-01-01", periods=5)
    cols = pd.MultiIndex.from_tuples(
        [
            ("Close", "AAPL"),
            ("High", "AAPL"),
            ("Low", "AAPL"),
            ("Open", "AAPL"),
            ("Volume", "AAPL"),
        ]
    )
    synthetic = pd.DataFrame(
        [
            [100.5, 101.0, 99.0, 100.0, 1_000_000],
            [101.5, 102.0, 100.0, 101.0, 1_000_000],
            [102.5, 103.0, 101.0, 102.0, 1_000_000],
            [103.5, 104.0, 102.0, 103.0, 1_000_000],
            [104.5, 105.0, 103.0, 104.0, 1_000_000],
        ],
        index=dates,
        columns=cols,
    )

    monkeypatch.setattr(data_mod.yfinance, "download", lambda *a, **kw: synthetic)

    out = data_mod._yfinance_download("AAPL", "2020-01-01", "2020-01-10")
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert len(out) == 5


def test_is_stale_true_when_cache_misses_early_history(tmp_path: Path) -> None:
    """Cache whose index.min() is after the requested start must be treated as stale."""
    today = pd.Timestamp("2020-01-08")
    df = pd.DataFrame(
        {"close": [1.0, 1.0]},
        index=pd.DatetimeIndex(
            [pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-07")]
        ),
    )
    path = tmp_path / "X.parquet"
    df.to_parquet(path)
    # Without start: last bar (2020-01-07) is within 1 day of today -> fresh.
    assert _is_stale(path, today) is False
    # With start=2020-01-01, cache only covers 2020-01-06..07 -> stale.
    assert _is_stale(path, today, start=pd.Timestamp("2020-01-01")) is True


def test_load_slices_to_requested_window(tmp_path: Path, fixture_aapl: Path) -> None:
    """load() must slice the returned frame to [start, end]."""
    out = load(
        ["AAPL"],
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-04"),
        cache_dir=str(tmp_path),
        today=pd.Timestamp("2020-01-08"),
    )
    df = out["AAPL"]
    assert df.index.min() >= pd.Timestamp("2020-01-02")
    assert df.index.max() <= pd.Timestamp("2020-01-04")
    # 2020-01-02 (Thu), 2020-01-03 (Fri) — Mon 2020-01-06 is outside window.
    assert len(df) == 2


def test_load_redownloads_when_cache_does_not_cover_start(
    tmp_path: Path, fixture_aapl: Path
) -> None:
    """If cache.index.min() is after requested start, load() must re-download."""
    with patch(
        "backtester.data._download_with_retry",
        return_value=_fixture_aapl_df(),
    ) as mock_dl:
        load(
            ["AAPL"],
            "2019-01-01",
            "2020-01-10",
            cache_dir=str(tmp_path),
            today=pd.Timestamp("2020-01-08"),
        )
    assert mock_dl.call_count == 1