# Backtesting Framework — Design Spec

**Date:** 2026-08-27
**Status:** Approved (pending user spec review)
**Path:** Architectural (greenfield project)

## Purpose

A complete, immediately usable Python backtesting framework for stocks and ETFs using daily bars from yfinance, with local parquet caching, multi-symbol portfolio management, risk overlays, performance metrics, and Monte Carlo simulation that preserves cross-position correlation. No UI — CLI + library use only.

## Goals & Non-Goals

**Goals**
- Download data once, cache locally as parquet, never re-download without `--refresh`.
- Run a vectorized, multi-symbol portfolio backtest with a small, opinionated API.
- Ship a set of common bundled strategies so users can run something on day one.
- Make adding a custom strategy a one-file affair with documented guidance.
- Surface standard performance + risk metrics and a SPY benchmark comparison.
- Stress-test outcomes with Monte Carlo simulation that respects correlation.

**Non-Goals**
- Intraday timeframes (1m/1h) — daily only.
- Asset classes outside stocks/ETFs (no crypto/FX/options in v1).
- Live trading / broker integration.
- Event-driven execution / partial fills / order book simulation.
- Web UI or notebook dashboard (CLI + library only).

## Stack

- **Language:** Python 3.11+
- **Data:** `yfinance` for download, `pandas`, `numpy`, `pyarrow` for parquet I/O.
- **Math:** `numpy`, `scipy.stats` (for Monte Carlo multivariate normal).
- **Charts:** `matplotlib`.
- **Console:** `rich` (fallback: plain text).
- **CLI:** `argparse`.
- **Tests:** `pytest`, `mypy --strict`, `ruff`, `black`.

## Package Layout

```
backtesting_claude/
├── pyproject.toml
├── README.md
├── .gitignore
├── data/                  # parquet cache (gitignored, auto-created)
├── strategies/            # user-authored + bundled strategy modules
│   ├── __init__.py
│   ├── _template.py       # copy-paste skeleton for new strategies
│   ├── sma_cross.py
│   ├── momentum.py
│   ├── mean_reversion.py
│   ├── rsi_2.py
│   ├── buy_and_hold.py
│   └── spy_benchmark.py
├── backtester/
│   ├── __init__.py
│   ├── data.py            # yfinance download + parquet cache
│   ├── strategy.py        # Strategy ABC + SignalFrame contract
│   ├── engine.py          # vectorized multi-symbol portfolio backtester
│   ├── portfolio.py       # PortfolioConfig + sizing + rebalancing
│   ├── risk.py            # stops, take-profit, max drawdown circuit breaker
│   ├── costs.py           # commission, slippage, short borrow
│   ├── metrics.py         # return / drawdown / trade / exposure / benchmark
│   ├── benchmark.py       # SPY buy-and-hold
│   ├── montecarlo.py      # correlated Monte Carlo simulation
│   ├── report.py          # console summary + matplotlib charts + JSON dump
│   └── cli.py             # argparse entrypoint (`python -m backtester`)
└── tests/
    ├── conftest.py
    ├── fixtures/          # recorded parquet + small synthetic CSVs
    ├── test_data.py
    ├── test_strategy.py
    ├── test_engine.py
    ├── test_portfolio.py
    ├── test_risk.py
    ├── test_costs.py
    ├── test_metrics.py
    ├── test_benchmark.py
    ├── test_montecarlo.py
    └── test_cli.py
```

## Data Pipeline (`data.py`)

**Public API**

```python
def load(
    tickers: list[str],
    start: date | str,
    end: date | str,
    refresh: bool = False,
    cache_dir: Path | str = "./data",
) -> dict[str, pd.DataFrame]:
    """Return {ticker -> DataFrame[open, high, low, close, volume]}."""
```

**Behavior**
- For each ticker, load `cache_dir/{ticker}.parquet` if present.
- If `refresh=True`, OR file missing, OR last bar in file is older than `yesterday`: download via `yfinance.download(ticker, start=start, end=end, auto_adjust=True)` and overwrite parquet.
- Result DataFrames: columns `[open, high, low, close, volume]`, tz-naive date index, ascending, deduped.

**Failure modes**
- A single ticker download failure → log warning, return empty frame for that ticker, continue.
- All tickers fail → raise `InsufficientDataError`.
- Network errors → one retry with exponential backoff (0.5s, 2s), then fail.
- Bad ticker symbol → yfinance returns empty → treated as failure.

**CLI subcommand:** `python -m backtester download --tickers AAPL,MSFT --start 2010-01-01`

## Strategy API (`strategy.py`)

```python
class Strategy(ABC):
    name: str = "Strategy"

    def __init__(self, **params): ...

    @abstractmethod
    def generate_signals(
        self, prices: dict[str, pd.DataFrame]
    ) -> dict[str, pd.Series]:
        """Return {ticker -> Series of values in {-1, 0, +1}}."""
        ...

    # Optional hooks — default no-ops
    def on_start(self, prices: dict[str, pd.DataFrame]) -> None: ...
    def on_bar(self, date: pd.Timestamp, prices: dict[str, pd.DataFrame]) -> None: ...
```

**Contract**
- Signals are interpreted as **desired position state**. A signal of `+1` at date N triggers a long entry at date N+1 open.
- Values restricted to `{-1, 0, +1}` (short / flat / long).
- Strategies may be univariate (per-ticker) or cross-sectional (look across tickers).
- Strategy receives the **full** price history for context; the engine handles warm-up correctly (signals on the first `slow-1` bars are meaningless and ignored).

**Bundled strategies**

| File | Class | Default params |
|---|---|---|
| `sma_cross.py` | `SMACross` | fast=20, slow=50 |
| `momentum.py` | `Momentum` | lookback=252, skip=21, top_n=5 |
| `mean_reversion.py` | `MeanReversionBollinger` | window=20, num_std=2.0 |
| `rsi_2.py` | `RSI2` | rsi_window=2, oversold=10, overbought=90 |
| `buy_and_hold.py` | `BuyAndHold` | (none) |
| `spy_benchmark.py` | `SPYBenchmark` | (none) |

## Portfolio Management (`portfolio.py`)

```python
@dataclass
class PortfolioConfig:
    initial_capital: float = 100_000
    position_sizing: Literal["equal_weight", "vol_target", "fixed_fractional"] = "equal_weight"
    target_vol: float | None = None           # only used if vol_target, annualized
    fixed_fraction: float = 0.10              # only used if fixed_fractional
    max_positions: int | None = None          # None = unlimited
    target_gross_exposure: float = 1.0        # cap on sum(|weights|)
    target_net_exposure: float = 1.0          # cap on |sum(longs) - sum(shorts)|
    rebalance: Literal["on_signal", "daily", "weekly", "monthly"] = "on_signal"
```

**Sizing transforms (applied to raw target weights)**

- `equal_weight` — each active signal gets `1/N` of `target_net_exposure`, scaled so gross = `target_gross_exposure`.
- `vol_target` — rescale each position so its contribution to portfolio vol is proportional to `1 / realized_vol`, where `realized_vol` is the rolling 20-day annualized standard deviation of daily log returns of that ticker. Raw weight for ticker `i` becomes `raw_w_i / realized_vol_i`, then renormalized so sum = `target_net_exposure` and sum(|w|) = `target_gross_exposure`. The `target_vol` field is reserved for a future portfolio-vol targeting extension; v1 uses inverse-vol weighting only.
- `fixed_fractional` — cap each position at `fixed_fraction` of equity; remaining capital stays cash.

**Rebalancing**
- `on_signal` (default) — positions only change when the signal vector changes.
- `daily` / `weekly` / `monthly` — force a rebalance to target weights on a calendar cadence regardless of signals. Weeks align to ISO weeks; months to month-start.

**Drift handling**
Between rebalance days, weights naturally drift as prices move. The engine records positions at each bar; rebalance deltas trigger trades; drift is informational.

## Engine (`engine.py`)

```python
def run(
    strategy: Strategy,
    prices: dict[str, pd.DataFrame],
    portfolio_config: PortfolioConfig,
    cost_config: CostConfig,
    risk_config: RiskConfig,
    benchmark_prices: pd.DataFrame | None = None,
) -> BacktestResult:
    ...
```

**Algorithm (vectorized, multi-symbol)**

1. Call `strategy.generate_signals(prices)` → `signals: dict[ticker, Series]`.
2. Build `raw_weights[ticker, date]` from signals:
   - For each date, take active signals (non-zero), normalize so `sum(signal) / N_active = target_net_exposure / N_active`.
   - Scale so `sum(|weight|) = target_gross_exposure`.
3. Apply `max_positions` filter — keep top-N by `|signal|`, drop the rest.
4. Apply sizing transform (equal_weight / vol_target / fixed_fractional).
5. Apply rebalance cadence — convert raw weights into `target_weights[ticker, date]` honoring `rebalance`.
6. Convert weights to share counts using next bar's open price, accounting for cash & existing positions.
7. Apply costs from `cost_config` → fill at `open * (1 ± slippage_pct)`, commission deducted from cash.
8. Update positions, cash, equity curve.
9. Apply risk overlay (`risk.py`) per bar after fills.
10. Record every trade in `trades` DataFrame.

**BacktestResult**

```python
@dataclass
class BacktestResult:
    strategy_name: str
    params: dict
    period: tuple[date, date]
    tickers: list[str]
    equity: pd.Series                    # portfolio equity over time
    positions: pd.DataFrame              # shares held per ticker per date
    weights: pd.DataFrame                # target weight per ticker per date (post-risk)
    trades: pd.DataFrame                 # entry/exit, ticker, shares, price, pnl, reason
    cash: pd.Series                      # cash balance over time
    prices: dict[str, pd.DataFrame]      # OHLCV per ticker, indexed by date (same as input to run())
    signals: dict[str, pd.Series]        # raw signals for inspection
    benchmark_equity: pd.Series | None   # SPY buy-and-hold, normalized to same start
    metrics: MetricsReport               # computed post-run
```

## Risk Module (`risk.py`)

```python
@dataclass
class RiskConfig:
    stop_loss_pct: float | None = None      # 0.08 = 8% from entry
    take_profit_pct: float | None = None    # 0.20 = 20% from entry
    trailing_stop_pct: float | None = None  # alternative to fixed stop
    max_drawdown_pct: float | None = None   # 0.20 = halt at 20% DD

def apply_risk_overlay(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    entry_bars: pd.DataFrame,            # bar index at which each position was opened (NaN if closed)
    equity: pd.Series,
    risk_config: RiskConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Returns (modified_positions, modified_entry_prices, modified_trailing_highs, halt_flag)."""

def update_entry_state(
    positions: pd.DataFrame,
    entry_prices: pd.DataFrame,
    trailing_highs: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    current_bar: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Engine helper: for each open position, set entry_price if newly opened, and update trailing_high = max(trailing_high, high)."""
```

**Engine state for risk**: the engine maintains `entry_prices` and `trailing_highs` DataFrames aligned to positions. When a new position is opened, `entry_price = open` of the fill bar. `trailing_high` is the running maximum of the ticker's `high` from entry bar through the current bar (inclusive). If a position is closed, that cell is reset to NaN.

**Per-bar logic**

1. For each open position at current bar:
   - If `stop_loss_pct` set and `close / entry_price - 1 <= -stop_loss_pct` → force-close, reason=`stop_loss`.
   - If `take_profit_pct` set and `close / entry_price - 1 >= take_profit_pct` → force-close, reason=`take_profit`.
   - If `trailing_stop_pct` set and `close / trailing_high - 1 <= -trailing_stop_pct` → force-close, reason=`trailing_stop`.
2. After fills, compute running peak of equity. If `(equity / peak - 1) <= -max_drawdown_pct`:
   - Flatten all positions to cash.
   - Set a portfolio-level `halt_flag = True` — engine refuses new entries until equity recovers to within `max_drawdown_pct / 2` of peak.
3. All forced exits recorded in `trades` DataFrame with their `reason`.

## Costs (`costs.py`)

```python
@dataclass
class CostConfig:
    commission_per_share: float = 0.0
    min_commission_per_order: float = 0.0
    slippage_pct: float = 0.0              # applied to fill price
    borrow_rate_annual: float = 0.0        # for shorts; daily accrual
```

**Fill model**
- Buy `b` shares at open `O`: fill price = `O * (1 + slippage_pct)`, commission = `max(b * commission_per_share, min_commission_per_order)`.
- Sell `b` shares at open `O`: fill price = `O * (1 - slippage_pct)`, commission as above.
- Short borrow: each day a short position is held, `borrow_rate_annual / 252` is deducted from cash, computed on `|shares * close|`.

**Defaults philosophy:** zero costs so naive backtests match academic results. CLI flags opt into realism.

## Benchmark (`benchmark.py`)

`get_benchmark_prices(start, end, ticker="SPY") -> pd.DataFrame`

Uses `data.load` internally. Returns SPY buy-and-hold equity curve normalized to `initial_capital`, plus daily returns. Used for alpha/beta/capture metrics.

If benchmark data unavailable (download failure), engine proceeds without benchmark and metrics that require it are reported as `None`.

## Metrics (`metrics.py`)

```python
@dataclass
class MetricsReport:
    # Returns
    total_return: float
    cagr: float
    volatility_annual: float
    sharpe: float | None
    sortino: float | None
    calmar: float | None

    # Drawdown
    max_drawdown: float
    max_drawdown_duration_days: int
    current_drawdown: float

    # Trades
    total_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    win_loss_ratio: float
    expectancy: float
    avg_holding_period_days: float
    best_trade: float
    worst_trade: float
    long_trade_count: int
    short_trade_count: int
    long_avg_pnl: float
    short_avg_pnl: float

    # Exposure
    avg_gross_exposure: float
    avg_net_exposure: float
    time_in_market: float
    per_symbol_pnl: dict[str, float]

    # Benchmark
    alpha: float | None
    beta: float | None
    information_ratio: float | None
    up_capture: float | None
    down_capture: float | None
```

Computed from `BacktestResult`. Single function `compute(result, risk_free=0.0) -> MetricsReport`. All annualization uses 252 trading days.

## Monte Carlo (`montecarlo.py`)

```python
def simulate(
    result: BacktestResult,
    n_simulations: int = 1000,
    horizon_days: int = 252,
    method: Literal["block_bootstrap", "multivariate_normal", "iid"] = "block_bootstrap",
    block_size: int | None = None,           # default = sqrt(n_days)
    seed: int | None = None,
    ruin_threshold: float = 0.5,             # fraction of initial capital
) -> MonteCarloResult: ...
```

```python
@dataclass
class MonteCarloResult:
    final_equity: np.ndarray                  # (n_simulations,)
    equity_paths: np.ndarray                  # (n_simulations, horizon_days)
    max_drawdown: np.ndarray
    sharpe: np.ndarray
    probability_of_ruin: float
    confidence_bands: dict[int, np.ndarray]   # {5:..., 25:..., 50:..., 75:..., 95:...}
    correlation_matrix: pd.DataFrame          # empirical correlation between position returns
    method: str
    horizon_days: int
    n_simulations: int
```

**Methods**

- `block_bootstrap` (default): sample consecutive blocks of historical daily returns (block size = `sqrt(n_days)`). Preserves within-position autocorrelation.
- `multivariate_normal`: estimate mean + covariance matrix of daily position returns; draw correlated normals. Preserves cross-position correlation by construction.
- `iid`: independent resampling of daily returns. Kept as a baseline; framework logs a warning when selected because it ignores correlation.

**Algorithm**

1. Compute per-position daily return series from `BacktestResult.positions` and `BacktestResult.prices`. For each ticker, daily return `r_i[t] = (close[t] / close[t-1]) - 1` over days when the position was held. Build a `daily_returns` matrix `(T x N)` of position returns.
2. Estimate joint distribution per `method`.
3. For each of `n_simulations`:
   - Resample a return path of length `horizon_days` for each position.
   - Reconstruct portfolio equity by applying resampled returns to the same dollar positions held on each bar in the original backtest, summed across positions, with cash earning 0.
   - Track equity path, max drawdown, per-path Sharpe (annualized).
4. Aggregate to distributions; compute 5/25/50/75/95 percentile bands across simulations; compute `probability_of_ruin = mean(final_equity < ruin_threshold * initial_capital)`.

**Correlation handling**

The entire point of this module: show the user that portfolio outcomes are NOT the sum of independent position outcomes. Block bootstrap preserves within-position autocorrelation; multivariate normal preserves cross-position correlation via the covariance matrix. The empirical `correlation_matrix` is returned so the user can see which positions move together.

## Reporting (`report.py`)

**Console summary** — always printed using `rich` if available, plain text otherwise. Layout shown in design chat (already approved).

**Charts** — matplotlib, single multi-panel PNG:

1. Equity curve vs benchmark (linear + log toggle).
2. Underwater drawdown curve.
3. Monthly returns heatmap.
4. Rolling 60-day Sharpe.
5. *(Monte Carlo only)* Equity cone with 5/25/50/75/95 percentile bands + path swarm.

Saved to `reports/{strategy_name}_{timestamp}.png`.

**JSON report** — machine-readable, saved to `reports/{strategy_name}_{timestamp}.json`. Includes all metrics, params, period, and a `trades_hash` so identical runs produce identical hashes.

## CLI (`cli.py`)

```
python -m backtester download
    --tickers AAPL,MSFT,GOOG
    [--start 2010-01-01] [--end 2024-12-31]
    [--refresh]
    [--cache-dir ./data]

python -m backtester run
    --strategy strategies/sma_cross.py
    [--strategy-params fast=10 slow=30]
    [--tickers AAPL,MSFT,...]
    [--start 2010-01-01] [--end 2024-12-31]
    [--capital 100000]
    [--sizing equal_weight|vol_target|fixed_fractional]
    [--target-vol 0.15] [--fixed-fraction 0.10]
    [--max-positions 10]
    [--gross 1.0] [--net 1.0]
    [--rebalance on_signal|daily|weekly|monthly]
    [--commission 0.005] [--slippage 0.0005] [--borrow 0.03]
    [--stop-loss 0.08] [--take-profit 0.20] [--max-drawdown 0.20]
    [--benchmark SPY]
    [--output reports/] [--no-plot] [--no-json]
    [--risk-free 0.04]

python -m backtester simulate
    --strategy strategies/sma_cross.py
    [--strategy-params ...] [--tickers ...] [--start ...] [--end ...]
    [--n 1000] [--horizon 252]
    [--method block_bootstrap|multivariate_normal|iid]
    [--seed 42]
    [--output reports/]

python -m backtester compare
    reports/a.json reports/b.json [...]
```

**Strategy discovery:** `--strategy path.py` imports the module, finds the first `Strategy` subclass, instantiates it with default params. Override with `--strategy-params key=value` parsed into kwargs.

## Custom Strategy Authoring

README section: **"Writing Your First Strategy"** walks through:

1. Copy `strategies/_template.py` to `strategies/my_strategy.py`.
2. Rename the class; implement `generate_signals`.
3. Run: `python -m backtester run strategies/my_strategy.py --tickers AAPL`.
4. Inspect `reports/my_strategy_*.json` and the PNG.

Template (`strategies/_template.py`):

```python
from backtester.strategy import Strategy
import pandas as pd

class MyStrategy(Strategy):
    name = "my_strategy"

    def __init__(self, lookback: int = 20):
        self.lookback = lookback

    def generate_signals(self, prices):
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

## Testing Approach

TDD per superpowers workflow. Coverage targets:

| File | Tests |
|---|---|
| `test_data.py` | parquet cache hit/miss/stale paths; network failure retries; insufficient data error. Uses fixture parquet files. One `@pytest.mark.network` integration test. |
| `test_strategy.py` | signal contract (`{-1,0,+1}` values, index alignment); bundled strategies produce expected signals on toy data. |
| `test_engine.py` | P&L math against hand-derived expected values for toy strategies; cash/position accounting; share rounding. |
| `test_portfolio.py` | each sizing method produces correct weights; max_positions cap; gross/net exposure caps; rebalance cadence. |
| `test_risk.py` | stop-loss / take-profit / trailing-stop / max-drawdown all fire on specific synthetic paths; halt behavior. |
| `test_costs.py` | commission + min; slippage direction; short borrow daily accrual. |
| `test_metrics.py` | known-answer tests with hand-crafted return series for every metric. |
| `test_benchmark.py` | alpha/beta/capture against synthetic correlated series. |
| `test_montecarlo.py` | MVN preserves empirical correlation; block bootstrap block size honored; probability_of_ruin monotonic in ruin_threshold. |
| `test_cli.py` | subprocess smoke tests for `download`, `run`, `simulate`, `compare` against example strategy. |

**Dev tooling:** `make test`, `make lint`, `make typecheck`. Pre-commit optional.

## Defaults & Configuration Summary

| Setting | Default | Rationale |
|---|---|---|
| Costs | zero | match academic results out of the box |
| Risk overlays | disabled | opt-in realism |
| Rebalance | on_signal | simplest, lowest churn |
| Position sizing | equal_weight | most intuitive |
| Initial capital | 100,000 | round number |
| Benchmark | SPY | standard US equity benchmark |
| Risk-free rate | 0 | configurable per-run |
| Monte Carlo n | 1000 | balance of speed and stability |
| Monte Carlo horizon | 252 | 1 year of trading days |
| Block size | sqrt(n_days) | common bootstrap heuristic |
| Cache dir | `./data` | project-local, gitignored |

## Out of Scope (Future Work)

- Intraday timeframes.
- Asset classes beyond stocks/ETFs (crypto, FX, options, futures).
- Live trading / broker integration.
- Event-driven execution / partial fills / order book simulation.
- Walk-forward optimization.
- Tax modeling.
- Multi-strategy blending / allocation across strategies.
- Web UI / hosted dashboard.

## Open Questions

None at design-approval time. All clarifying questions resolved during brainstorming.