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