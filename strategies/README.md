# Bundled Strategies — Reference

Ten ready-to-run strategies plus a blank template. Each is a small `Strategy` subclass — see the [Custom Strategy Guide](../../docs/engine-data-flow.md) for the signal contract.

## At a glance

| File | Class | Default params | Direction | Family |
|------|-------|----------------|-----------|--------|
| `sma_cross.py` | `SMACross` | fast=20, slow=50 | long / short / flat | Trend-following |
| `trend_following_donchian.py` | `TrendFollowingDonchian` | lookback=50, long_only=True | breakout long / short (optional) | Trend-following |
| `trend_following_momentum.py` | `TrendFollowingMomentum` | lookback=252, skip=21, long_only=True | sign-of-return | Trend-following |
| `turtle.py` | `Turtle` | system="S1", long_only=True | breakout long / short (optional) | Trend-following (Turtle) |
| `momentum.py` | `Momentum` | lookback=252, skip=21, top_n=5 | long / short / flat | Cross-sectional |
| `pair_trading.py` | `PairTradingZScore` | ticker_a=None, ticker_b=None, lookback=60, entry_z=2.0, exit_z=0.5 | paired long/short | Pair trading |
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

## 5. TrendFollowingDonchian — Donchian Breakout

**File:** `strategies/trend_following_donchian.py`
**Class:** `TrendFollowingDonchian(lookback=50, long_only=True)`

### Logic

Compute the rolling N-bar max of `high` and the rolling N-bar min of `low`, both shifted by one bar (so they reference the *prior* N-bar range). Enter long when `close > upper`; if `long_only=False`, also enter short when `close < lower`. Signals are persistent — the strategy holds +1 (or −1) every bar it is in a position; only an opposite-side break exits back to flat.

### Pseudocode

```python
upper = high.rolling(lookback).max().shift(1)   # yesterday's N-bar high
lower = low .rolling(lookback).min().shift(1)   # yesterday's N-bar low

state = 0          # 0=flat, +1=long, -1=short
for each bar:
    if state == 0 and close > upper: state = +1, signal = +1
    if state == 0 and close < lower: state = -1, signal = -1   # only if long_only=False
    if state == +1 and close < lower: state = 0                 # exit long
    if state == -1 and close > upper: state = 0                 # exit short
    while state != 0: signal = sign(state)                      # persist
```

### Data it looks at

- `prices[t]["high"]` and `low` (used for the breakout levels) plus `close` (trigger)
- Rolling window of 50 days by default
- Per-ticker; no cross-sectional comparison

### Rationale

The classic "turtle" breakout popularized by Richard Dennis in the 1980s. The bet: trends persist long enough that being early on a breakout is rewarded; the opposite-side break acts as a stop-loss and exits the trend efficiently. Symmetric long/short ("dual-turtle") is the textbook form, but the bundled default is long-only because equity shorts carry borrow costs that pure backtests understate.

### When to use

- Markets with sustained trends (FX, commodities, large-cap sector ETFs)
- `lookback=20` is faster but choppier; `lookback=50` is closer to the original Turtle
- Pair with vol- or ATR-based position sizing (already supported by `PortfolioConfig`)
- Avoid on range-bound instruments — pure trend strategies lose money to false breakouts there

---

## 6. TrendFollowingMomentum — Sign of Trailing Return

**File:** `strategies/trend_following_momentum.py`
**Class:** `TrendFollowingMomentum(lookback=252, skip=21, long_only=True)`

### Logic

Compute the trailing return over a fixed window `[close.shift(skip+lookback), close.shift(skip)]` — i.e., the past `lookback` days *excluding* the most recent `skip` days. Signal is the sign of that return: +1 if positive, 0 (or −1 if `long_only=False`) if non-positive. No explicit state machine — the engine targets the current signal value continuously.

### Pseudocode

```python
ret = close.shift(skip) / close.shift(skip + lookback) - 1.0

signal =  1 if ret >  0                # long_only=True
       = -1 if ret <  0                # only if long_only=False
       =  0 otherwise (NaN or zero)
```

### Data it looks at

- `prices[t]["close"]` per ticker
- Total window: `lookback + skip` trading days (default 273 ≈ 13 months)
- Per-ticker; no cross-sectional comparison

### Rationale

Time-series momentum ("what's been going up keeps going up") is the per-ticker counterpart to cross-sectional momentum (`Momentum`). Moskowitz & Pedersen (2013, "Time Series Momentum") showed it works across asset classes — FX, equity index, commodity, and bond futures. The **skip** parameter is critical: Jegadeesh & Titman's short-term reversal effect means the most recent month tends to revert, hurting raw momentum. `skip=21` (one month) is the empirical sweet spot; `skip=0` is closer to "pure" trailing return.

Unlike `Momentum`, this strategy treats each ticker independently — there's no cross-sectional ranking, so it scales naturally to a single-instrument use case.

### When to use

- Liquid futures or ETFs across a broad universe (works with multi-name OR single-name)
- Long horizons — `lookback=252` is monthly-scale; signals fire sparsely
- Combine long-only mode with a quality/value filter in real deployment; long/short mode requires borrowable instruments
- `long_only=False` is appropriate only when underlying is borrowable and shorts are cost-effective (futures, liquid ETFs)

---

## 7. Turtle — Canonical Turtle System 1 / System 2

**File:** `strategies/turtle.py`
**Class:** `Turtle(system="S1", long_only=True)`

### Logic

Implements the breakout-only core of the original 1980s Turtle Trading System. Distinct from `TrendFollowingDonchian` in one key way: it uses **separate entry and exit lookbacks**, with the exit lookback strictly shorter than the entry lookback.

- **System 1** (`entry_lookback=20`, `exit_lookback=10`): fast, responsive — many signals.
- **System 2** (`entry_lookback=55`, `exit_lookback=20`): slow, smoother — fewer but higher-conviction signals.

Long-only by default; pass `long_only=False` for symmetric long/short on the same breakouts.

### Pseudocode

```python
upper_entry = high.rolling(entry_lookback).max().shift(1)   # yesterday's N-bar high
lower_exit  = low .rolling(exit_lookback ).min().shift(1)   # yesterday's M-bar low

state = 0   # 0=flat, +1=long
for each bar:
    if state == 0 and close > upper_entry: state = +1, signal = +1
    if state == +1 and close < lower_exit: state = 0           # exit
    while state == +1: signal = +1                              # persist
```

### Data it looks at

- `prices[t]["high"]` and `low` (for breakout / exit levels) plus `close` (trigger)
- Rolling windows: System 1 uses 20 and 10 bars; System 2 uses 55 and 20 bars
- Per-ticker; no cross-sectional comparison

### Rationale

The Turtle Trader rules were taught by Richard Dennis to a group of students in 1983 as an experiment to test the thesis that great trading could be taught rather than being innate. The breakout framework was the canonical systematic trend-following system of the era — long entry on a long-period high, faster exit on a long-period low, long-only.

The separate entry/exit lookbacks are the defining feature: once a position is established, it runs until *anything* meaningful happens, but is exited on a much tighter reversal — preventing the position from bleeding through choppy consolidations. The two-system structure (S1 aggressive, S2 conservative) was the Turtles' diversification — adding them in parallel reduces whipsaw.

### When to use

- Liquid futures or ETFs (the original was commodities; the long-only constraint reflects that)
- For true Turtle-style deployment, run S1 and S2 in parallel (each as a separate backtest) and combine — the original Turtles ran both systems simultaneously and held the overlapping trades
- This bundled version is the **breakout core** only — the original also had ATR-based unit sizing, pyramiding (adding to winners), and stop levels. Those are layered on top, not part of this strategy.
- Pair with the framework's position sizing (`vol_target` or `fixed_fractional`) to mirror the original's vol-normalized bet sizing

---

## 8. PairTradingZScore — Paired Long/Short on Ratio Z-Score

**File:** `strategies/pair_trading.py`
**Class:** `PairTradingZScore(ticker_a=None, ticker_b=None, lookback=60, entry_z=2.0, exit_z=0.5)`

### Logic

The strategy trades a *single hardcoded pair*: compute `ratio = prices[ticker_a].close / prices[ticker_b].close`, then a rolling z-score against the ratio's recent mean and std. Enter a balanced long/short position when `z` crosses `±entry_z`:
- `z ≤ -entry_z` → **long A / short B** (the ratio is unusually low — bet on reversion up)
- `z ≥ +entry_z` → **short A / long B**
- Return to flat when `z` reverts to within `[-exit_z, +exit_z]` of zero.

State machine persists the position every bar it's held; entry uses the same threshold on both sides (`±entry_z`), exit uses a tighter band (`±exit_z`) to define "reverted enough".

### Pseudocode

```python
ratio = close_a / close_b
mean  = ratio.rolling(lookback).mean()
std   = ratio.rolling(lookback).std()
z     = (ratio - mean) / std

state = 0                # 0=flat, +1=long pair, -1=short pair
for each bar:
    z_t = z[t]
    if state == 0:
        if z_t <= -entry_z: state = +1
        if z_t >= +entry_z: state = -1
    elif state == +1 and z_t >= -exit_z: state = 0
    elif state == -1 and z_t <= +exit_z: state = 0
    signal_a = +1, signal_b = -1   if state == +1
    signal_a = -1, signal_b = +1   if state == -1
    otherwise                      signals are 0
```

### Data it looks at

- `prices[ticker_a]["close"]` AND `prices[ticker_b]["close"]` — both required
- All other tickers in the universe get `0` signals (not traded)
- Rolling window of 60 bars; both entry (2.0) and exit (0.5) z-score thresholds exposed

### Rationale

The classic statistical-arbitrage / pairs-trading idea (Gatev, Goetzmann, Rouwenhorst 2006): two cointegrated instruments drift around a stable equilibrium spread; large deviations from that equilibrium are likely to revert. The framework expresses the pair as opposing `+1 / -1` signals on the two tickers — the existing `compute_weights` (`backtester/portfolio.py:35`) leaves balanced long/short rows untouched, so each leg gets ~half the gross budget by default.

**Important caveat:** this is the price-ratio variant. The spread is `A − β·B` rather than `A / B` for hedge-ratio-adjusted pair trading. If `A` and `B` are very different in scale or have a non-trivial cointegration slope, the simple ratio can drift over time and produce noisy z-scores. Use `lookback` long enough for the ratio's mean to be stable.

**CLI usage:** `ticker_a` and `ticker_b` default to `None` — when both are omitted, the strategy picks the first two tickers from `--tickers` (in the order you passed them). This makes the CLI command intuitive:

```bash
python -m backtester run \
    --strategy strategies/pair_trading.py \
    --tickers XOM,CVX \
    --start 2022-01-01 --end 2022-12-31
```

To target specific legs of a larger universe, pass them explicitly:

```bash
python -m backtester run \
    --strategy strategies/pair_trading.py \
    --strategy-params ticker_a=KO ticker_b=PEP \
    --tickers AAPL,KO,PEP,MSFT \
    --start 2022-01-01 --end 2022-12-31
```

### When to use

- Two instruments with a known, stable equilibrium relationship (e.g., ETF pairs like `SPY/IVV`, `KO/PEP`, two co-moving equities in the same sector)
- Both legs must be liquid and borrowable (the short leg accumulates borrow cost)
- Combine with a cointegration test (Engle-Granger) out-of-sample to validate the pair before deploying
- Risk: the pair can break (e.g., during a merger, de-listing, or fundamental shift) — pair-loss events are notoriously tail-heavy

---

## 9. BuyAndHold — Reference Benchmark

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

## 10. SPYBenchmark — SPY-Only Reference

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

## 11. `_template.py` — Starter Template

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
| Sustained trends (FX, commodities, crypto) | `SMACross`, `TrendFollowingDonchian`, `TrendFollowingMomentum`, or `Turtle` | Capture long moves, fade noise |
| Range-bound / oscillating | `MeanReversionBollinger` or `RSI2` | Fade extremes, harvest reversion |
| Broad equity universe (10+ names) | `Momentum` | Cross-sectional ranking extracts relative signal |
| Single instrument | `SMACross`, `TrendFollowingDonchian`, or `RSI2` | Cross-sectional needs a universe |
| Cointegrated pair (2 instruments with stable spread) | `PairTradingZScore` | Trade the spread instead of absolute direction |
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