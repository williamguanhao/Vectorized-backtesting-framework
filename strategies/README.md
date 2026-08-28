# Bundled Strategies — Reference

Six ready-to-run strategies plus a blank template. Each is a small `Strategy` subclass — see the [Custom Strategy Guide](../../docs/engine-data-flow.md) for the signal contract.

## At a glance

| File | Class | Default params | Direction | Family |
|------|-------|----------------|-----------|--------|
| `sma_cross.py` | `SMACross` | fast=20, slow=50 | long / short / flat | Trend-following |
| `momentum.py` | `Momentum` | lookback=252, skip=21, top_n=5 | long / short / flat | Cross-sectional |
| `mean_reversion.py` | `MeanReversionBollinger` | window=20, num_std=2.0 | long / short / flat | Mean reversion |
| `rsi_2.py` | `RSI2` | rsi_window=2, oversold=10, overbought=90 | long / short / flat | Mean reversion |
| `buy_and_hold.py` | `BuyAndHold` | (none) | always long | Reference benchmark |
| `spy_benchmark.py` | `SPYBenchmark` | (none) | long SPY / flat others | Reference benchmark |
| `_template.py` | `MyStrategy` | lookback=20 | starter | User template |

All strategies produce signals in `{-1, 0, +1}` per ticker per bar, aligned to the price index. The engine handles cash, sizing, fills, and risk.

---

## 1. SMACross — Trend-Following Crossover

**File:** `strategies/sma_cross.py`
**Class:** `SMACross(fast=20, slow=50)`

### Logic

Compute two simple moving averages of close (one fast, one slow). When the fast crosses above the slow, the trend is up → go long. When it crosses below → go short. Otherwise stay flat.

### Pseudocode

```python
fast_ma = close.rolling(fast).mean()
slow_ma = close.rolling(slow).mean()

signal =  1  if fast_ma > slow_ma
       = -1  if fast_ma < slow_ma
       =  0  otherwise           # rare: only on the exact crossing day
```

### Data it looks at

- `prices[t]["close"]` for each ticker
- Two rolling windows: `fast` days and `slow` days
- Per-ticker; no cross-sectional comparison

### Rationale

The granddaddy of systematic trend-following. Trend-following has been documented since the 1800s (and was the basis of the original "turtle" experiments in the 1980s). The economic justification is **trend persistence** driven by slow-moving fundamentals (earnings revisions, capital flows, sentiment regimes) — once a trend starts, it tends to continue long enough to outlast the lag in entry signals. Academic evidence: Hurst, Ooi, Pedersen (2017) show simple SMA-time-series-momentum has positive expected returns across decades and asset classes.

### When to use

- Markets with sustained trends (FX, commodities, sector ETFs, crypto)
- Longer time horizons — slow enough that the `slow` window is meaningful (50+ days)
- Combine with position sizing and risk overlays; raw crossover signals alone have low hit rate (~35-45%)
- Be aware of **whipsaw losses** in choppy, range-bound regimes — consider adding an ATR-based filter

---

## 2. Momentum — Cross-Sectional

**File:** `strategies/momentum.py`
**Class:** `Momentum(lookback=252, skip=21, top_n=5)`

### Logic

For each bar, rank tickers by their **12-1 month return** (12-month return skipping the most recent month — the "skip" avoids the well-documented short-term reversal effect). Long the top-N tickers by that score; short the bottom-N. Everything else is flat.

### Pseudocode

```python
# Per-bar score per ticker
score[t] = close.shift(skip) / close.shift(lookback) - 1

# Rank cross-sectionally; long top_n, short bottom_n
ranks = score.rank(axis=1, ascending=False, na_option="bottom")
signal[t] =  1 if ranks[t] <= top_n
          = -1 if ranks[t] > n_tickers - top_n
          =  0  otherwise
```

### Data it looks at

- `prices[t]["close"]` for **every** ticker — must be cross-sectional
- Total window: `lookback + skip = 273` trading days (~13 months) of history
- Output signals are relative to the universe: with 3 tickers and `top_n=5`, top 5 = all tickers (and bottom 5 = all tickers) — useless. Use `top_n` strictly less than `len(tickers) / 2`

### Rationale

Time-series momentum says "what's been going up keeps going up". Cross-sectional momentum says "what's been going up MORE than its peers keeps going up MORE than its peers". The latter is more robust because it strips out market beta — you're always long the winners and short the losers regardless of whether the market is rising or falling. Jegadeesh & Titman (1993) is the seminal paper; AQR's "Value and Momentum Everywhere" documents persistence across asset classes.

The **skip-the-last-month** part matters: Jegadeesh & Titman also documented that the most recent month exhibits reversal, not momentum. Skipping it improves signal-to-noise substantially.

### When to use

- A reasonably broad universe (10+ tickers — `top_n` needs to be a meaningful subset)
- Liquid, tradeable names (the strategy goes long/short, so all names must be borrowable for shorts)
- Monthly-to-quarterly rebalancing is implicit in the 252-day window
- Pair with quality/value filters in real-money deployment — pure momentum has crowded out

---

## 3. MeanReversionBollinger — Band Reversion

**File:** `strategies/mean_reversion.py`
**Class:** `MeanReversionBollinger(window=20, num_std=2.0)`

### Logic

Compute a rolling mean and rolling standard deviation of close. If close drops below `mean - k·std`, it's "too cheap" → long. If close rises above `mean + k·std`, it's "too rich" → short. Otherwise flat.

### Pseudocode

```python
sma = close.rolling(window).mean()
std = close.rolling(window).std()

signal =  1 if close < sma - num_std * std   # oversold → mean revert up
       = -1 if close > sma + num_std * std   # overbought → mean revert down
       =  0  otherwise
```

### Data it looks at

- `prices[t]["close"]` per ticker
- Rolling window of 20 days (default)
- Per-ticker; no cross-sectional comparison

### Rationale

Bollinger Bands were developed by John Bollinger in the 1980s. The bet: prices oscillate around a slowly-moving mean, and large deviations from that mean tend to revert (volatility clusters, but doesn't trend). When price closes outside the bands, it's a signal of temporary dislocation. Often paired with an RSI or volume confirmation in practice.

The 2-standard-deviation default means signals fire roughly 5% of trading days (under a Gaussian assumption) — sparse but high-conviction.

### When to use

- Range-bound instruments (FX pairs, mean-reverting ETFs, certain commodity spreads)
- Works better on shorter horizons than SMA cross — bands adapt to recent vol
- **Danger zone:** applying Bollinger to strongly trending stocks produces a constant stream of losing short signals (or losing long signals if you're fading a breakout). For trending instruments, prefer SMA cross.
- Pair with a trend filter (e.g., only take mean-reversion signals when the 50-day SMA is flat)

---

## 4. RSI2 — Connors-Style Mean Reversion

**File:** `strategies/rsi_2.py`
**Class:** `RSI2(rsi_window=2, oversold=10, overbought=90)`

### Logic

Compute the 2-period RSI (Relative Strength Index) of close. When RSI drops below 10, the ticker is in extreme short-term oversold territory → long. When RSI rises above 90, it's extreme overbought → short.

### Pseudocode

```python
delta   = close.diff()
gain    = delta.clip(lower=0).rolling(rsi_window).mean()
loss    = (-delta.clip(upper=0)).rolling(rsi_window).mean()
rsi     = 100 - 100 / (1 + gain / loss.replace(0, NaN))

signal =  1 if rsi < oversold    # connors: extreme dip
       = -1 if rsi > overbought  # connors: extreme spike
       =  0  otherwise
```

### Data it looks at

- `prices[t]["close"]` per ticker
- 2-day RSI — extremely short window
- Per-ticker

### Rationale

The classic Connors "RSI(2)" strategy from Connors & Alvarez (2009, "Short Term Trading Strategies That Work"). The 2-period RSI oscillates wildly day-to-day, so the 10/90 thresholds catch only the most extreme readings — historically these mark short-term bottoms/tops with high reliability. The full Connors strategy combines this with a longer-term trend filter (200-day MA) and a "streak" filter; the bundled version is the pure mean-reversion core.

### When to use

- Liquid ETFs and large-caps (high mean-reversion quality)
- Short holding periods (days to ~2 weeks)
- Combine with trend filter before going live — pure RSI(2) without trend filter has had long drawdown periods
- Not appropriate for low-liquidity names (RSI is noisy on illiquid data)

---

## 5. BuyAndHold — Reference Benchmark

**File:** `strategies/buy_and_hold.py`
**Class:** `BuyAndHold()`

### Logic

Always long every ticker. No parameters. No signal computation.

### Pseudocode

```python
for each ticker:
    signal[t] =  1   # always
```

### Data it looks at

- The list of tickers passed to `generate_signals(prices)`
- Nothing else

### Rationale

This is **the** baseline. Every backtest report should show a buy-and-hold comparison alongside the active strategy so you can see whether your active management is adding value beyond a passive position. Most quantitative strategies underperform buy-and-hold over short horizons — that's the realistic baseline.

In production-grade reports, use SPY as the buy-and-hold benchmark (not "buy-and-hold the universe you tested on") to avoid selection bias. The bundled `SPYBenchmark` strategy does exactly that.

### When to use

- Always, as a baseline comparison
- For sanity-checking: if your strategy can't beat buy-and-hold of the same universe, something is wrong
- Useful for understanding the absolute cost of the universe — fees, drawdowns, vol

---

## 6. SPYBenchmark — SPY-Only Reference

**File:** `strategies/spy_benchmark.py`
**Class:** `SPYBenchmark()`

### Logic

Long SPY if it's in the ticker universe; flat otherwise. Forces the backtest to compare against a **standardized market benchmark** rather than "buy and hold the same names you tested on".

### Pseudocode

```python
for ticker in prices:
    signal[ticker] = 1 if ticker.upper() == "SPY" else 0
```

### Data it looks at

- Just the ticker symbols; nothing else

### Rationale

Buy-and-hold of the **test universe** is selection-biased — you (or your strategy author) picked those tickers because they seemed interesting. SPY is the S&P 500 ETF — the most common institutional benchmark. Comparing an active strategy's returns to SPY's returns tells you whether you're adding value versus the market.

The metrics module pairs this with `get_benchmark_prices("SPY")` to compute alpha, beta, information ratio, and up/down capture.

### When to use

- As the input to `--benchmark` flag: `python -m backtester run --strategy strategies/your_strategy.py --tickers AAPL,MSFT --benchmark SPY`
- For metrics comparison: pass `benchmark_equity` to `compute_metrics(result, ...)` after loading SPY prices via `get_benchmark_prices`
- For headline reporting: every report should show "your strategy" vs "SPY" in the equity chart and the metrics table

---

## 7. `_template.py` — Starter Template

**File:** `strategies/_template.py`
**Class:** `MyStrategy(Strategy)`

A blank, working SMA-style strategy. Copy this file, rename the class, change the signal logic. See `notebooks/01_engine_step_by_step.ipynb` cell 10 for a worked example of iterating on parameters.

```python
class MyStrategy(Strategy):
    name = "my_strategy"

    def __init__(self, lookback: int = 20) -> None:
        super().__init__(lookback=lookback)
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

---

## Strategy families — picking one

| Market regime | First choice | Why |
|---|---|---|
| Sustained trends (FX, commodities, crypto) | `SMACross` or `Momentum` | Capture long moves, fade noise |
| Range-bound / oscillating | `MeanReversionBollinger` or `RSI2` | Fade extremes, harvest reversion |
| Broad equity universe (10+ names) | `Momentum` | Cross-sectional ranking extracts relative signal |
| Single instrument | `SMACross` or `RSI2` | Cross-sectional needs a universe |
| Reporting baseline | `SPYBenchmark` + buy-and-hold | Always compare to the market |

In practice, most quant shops blend multiple families — a trend-following sleeve for diversification against a mean-reversion sleeve, or a momentum overlay on top of a value/growth filter. The bundled strategies are educational scaffolds; production deployment typically combines them with risk overlays (the framework's `RiskConfig` provides stop-loss, take-profit, max-drawdown halt).

---

## Adding your own strategy

See `docs/engine-data-flow.md` for the full data-flow reference. The minimum contract is:

```python
from backtester.strategy import Strategy
import pandas as pd

class MyStrategy(Strategy):
    name = "my_strategy"
    def __init__(self, ...):
        super().__init__(...)      # populates self.params
        # your params here
    def generate_signals(self, prices: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
        out = {}
        for ticker, df in prices.items():
            # compute signals using df["open","high","low","close","volume"]
            sig = pd.Series(0, index=df.index, dtype=int)   # {-1, 0, +1}
            out[ticker] = sig
        return out
```

Then run: `python -m backtester run --strategy strategies/my_strategy.py --tickers AAPL,MSFT --start 2018-01-01`