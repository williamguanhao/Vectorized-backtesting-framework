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
    output_path = Path(output_path)  # accept str | Path
    # If the user passed a directory (no .json suffix), append the default filename.
    if output_path.suffix == "":
        output_path = output_path / f"{result.strategy_name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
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
    output_dir = Path(output_dir)  # accept str | Path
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

    daily_ret = equity.pct_change(fill_method=None).fillna(0.0)
    monthly = (1 + daily_ret).resample("ME").prod() - 1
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
