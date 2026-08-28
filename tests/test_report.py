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
