"""Monte Carlo simulation that respects cross-position correlation."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import multivariate_normal  # type: ignore[import-untyped]

from backtester.constants import TRADING_DAYS_PER_YEAR

if TYPE_CHECKING:
    from backtester.engine import BacktestResult

logger = logging.getLogger(__name__)


Method = Literal["block_bootstrap", "multivariate_normal", "iid"]


@dataclass
class MonteCarloResult:
    final_equity: npt.NDArray[np.float64]
    equity_paths: npt.NDArray[np.float64]
    max_drawdown: npt.NDArray[np.float64]
    sharpe: npt.NDArray[np.float64]
    probability_of_ruin: float
    confidence_bands: dict[int, npt.NDArray[np.float64]] = field(default_factory=dict)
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


def _block_bootstrap_draws(returns: npt.NDArray[np.float64], horizon: int, n_sims: int, block_size: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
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


def _mvn_draws(returns: npt.NDArray[np.float64], horizon: int, n_sims: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    mean = returns.mean(axis=0)
    cov = np.cov(returns, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    dist = multivariate_normal(mean=mean, cov=cov, allow_singular=True)
    return np.asarray(dist.rvs(size=(n_sims, horizon), random_state=rng), dtype=np.float64)


def _iid_draws(returns: npt.NDArray[np.float64], horizon: int, n_sims: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    T, A = returns.shape
    idx = rng.integers(0, T, size=(n_sims, horizon))
    return np.asarray(returns[idx], dtype=np.float64)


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

    # Max drawdown per simulation. Suppress divide-by-zero warnings for paths
    # whose peak is 0 (ruined immediately); treat those as -100% drawdown.
    with np.errstate(divide="ignore", invalid="ignore"):
        peaks = np.maximum.accumulate(equity_paths, axis=1)
        safe_peaks = np.where(peaks > 0, peaks, 1.0)
        dd = equity_paths / safe_peaks - 1.0
        # For paths whose peak was 0, force dd = -1 (total ruin).
        dd = np.where(peaks > 0, dd, -1.0)
    max_dd = dd.min(axis=1)

    # Sharpe per simulation (assuming rf=0). Replace zero divisors with 1 so
    # the quotient is 0 (matching np.nan_to_num's behavior on the result).
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_paths = np.where(equity_paths[:, :-1] != 0, equity_paths[:, :-1], 1.0)
        daily_ret = np.diff(equity_paths, axis=1) / safe_paths
    daily_ret = np.nan_to_num(daily_ret, nan=0.0, posinf=0.0, neginf=0.0)
    mean_r = daily_ret.mean(axis=1)
    std_r = daily_ret.std(axis=1)
    sharpe_arr = np.where(std_r > 0, mean_r / std_r * np.sqrt(TRADING_DAYS_PER_YEAR), 0.0)

    confidence_bands = {
        pct: np.percentile(equity_paths, pct, axis=0) for pct in (5, 25, 50, 75, 95)
    }

    prob_ruin = float(np.mean(final_equity < ruin_threshold * initial_capital))

    # Empirical correlation: pool across all simulations for a stable estimate.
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
