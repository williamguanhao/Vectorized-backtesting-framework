"""CLI entrypoint for `python -m backtester`."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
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
        print(f"  {t}: {len(df)} bars  ({df.index.min().date()} -> {df.index.max().date()})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    strategy = _load_strategy(Path(args.strategy))
    if args.strategy_params:
        kv = _parse_kv_params(args.strategy_params)
        # Re-instantiate with parsed params if the strategy class accepts them.
        try:
            strategy = type(strategy)(**kv)
        except TypeError:
            logger.warning(
                "Strategy %s does not accept %s; using defaults.",
                type(strategy).__name__,
                list(kv),
            )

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

    print(f"Monte Carlo ({args.method}): {args.n} simulations x {args.horizon} days")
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
    p_run.add_argument(
        "--sizing",
        choices=["equal_weight", "vol_target", "fixed_fractional"],
        default="equal_weight",
    )
    p_run.add_argument("--target-vol", type=float, default=None)
    p_run.add_argument("--fixed-fraction", type=float, default=0.10)
    p_run.add_argument("--max-positions", type=int, default=None)
    p_run.add_argument("--gross", type=float, default=1.0)
    p_run.add_argument("--net", type=float, default=1.0)
    p_run.add_argument(
        "--rebalance", choices=["on_signal", "daily", "weekly", "monthly"], default="on_signal"
    )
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
    p_sim.add_argument(
        "--method",
        choices=["block_bootstrap", "multivariate_normal", "iid"],
        default="block_bootstrap",
    )
    p_sim.add_argument("--seed", type=int, default=None)
    p_sim.add_argument("--risk-free", type=float, default=0.0)
    p_sim.add_argument("--capital", type=float, default=100_000.0)
    p_sim.add_argument(
        "--sizing",
        choices=["equal_weight", "vol_target", "fixed_fractional"],
        default="equal_weight",
    )
    p_sim.add_argument(
        "--rebalance", choices=["on_signal", "daily", "weekly", "monthly"], default="on_signal"
    )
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
