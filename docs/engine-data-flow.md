# Engine Data Flow

This document traces exactly what data flows into, through, and out of `backtester.engine.run`, with a diagram and a stage-by-stage walkthrough.

## Top-level signature

```python
def run(
    strategy: Strategy,
    prices: dict[str, pd.DataFrame],
    portfolio_config: PortfolioConfig,
    cost_config: CostConfig,
    risk_config: RiskConfig,
) -> BacktestResult: ...
```

One call, one result. All the heavy lifting happens inside.

## Data flow diagram

```
                  ┌─────────────────────┐
                  │  Strategy.generate_ │
                  │  signals(prices)    │
                  └──────────┬──────────┘
                             │ signals: dict[str, pd.Series] of {-1, 0, +1}
                             ▼
   prices: dict[str,        ┌─────────────────────────────────────┐
   pd.DataFrame]  ──────────▶│   _build_signal_frame               │
   ─────────────────────     │   align to common index             │
   {ticker: {open, high,      └──────────┬──────────────────────────┘
    low, close, volume}}                 │
   indexed by date                      │ signal_df: pd.DataFrame
                                        │   columns=tickers, rows=dates
                                        ▼
   portfolio_config       ┌──────────────────────────────────────┐
   ──────────────────────▶│  compute_weights(signal_df, prices,  │
                          │                  portfolio_config)    │
                          └──────────┬───────────────────────────┘
                                     │ weights: pd.DataFrame
                                     │   target weights per ticker per date
                                     ▼
                          ┌──────────────────────────────────────┐
                          │  apply_rebalance_cadence(weights,     │
                          │      dates, rebalance="on_signal")   │
                          └──────────┬───────────────────────────┘
                                     │
                                     ▼
                          ┌──────────────────────────────────────┐
                          │  weights.shift(1).fillna(0.0)        │
                          │  → no-lookahead guard: signal[N]     │
                          │    fills at open[N+1]                │
                          └──────────┬───────────────────────────┘
                                     │ target_weights_per_bar
                                     ▼
   ╔══════════════════════════════════════════════════════════════════╗
   ║  INNER LOOP — one iteration per bar (date):                     ║
   ║                                                                 ║
   ║   1. Compute portfolio value at today's open                    ║
   ║      portfolio_value = prev_cash + (prev_shares * open).sum()   ║
   ║                                                                 ║
   ║   2. Rebalance gate: skip trade if weights unchanged            ║
   ║      weights_changed = allclose(W[i], W[i-1])                   ║
   ║                                                                 ║
   ║   3. Compute target shares                                      ║
   ║      target_shares = round(weights[i] * portfolio_value /       ║
   ║                              opens[i])                          ║
   ║      deltas = target_shares - prev_shares                       ║
   ║                                                                 ║
   ║   4. Execute each non-zero delta at today's open                ║
   ║      BUY:  cash -= shares * fill_price + commission             ║
   ║      SELL: cash += shares * fill_price - commission             ║
   ║            (whether closing long or opening short)              ║
   ║                                                                 ║
   ║   5. Update entry / trailing-high / trailing-low state          ║
   ║                                                                 ║
   ║   6. Accrue short borrow cost                                   ║
   ║      cash -= |shares| * close * (borrow_rate / 252)             ║
   ║                                                                 ║
   ║   7. Mark to close for equity                                   ║
   ║      equity = cash + (shares * close).sum()                     ║
   ║                                                                 ║
   ║   8. Apply risk overlay (stop-loss, take-profit,                ║
   ║      trailing-stop, max-drawdown circuit breaker)               ║
   ║      → force-close at today's close if triggered                ║
   ║                                                                 ║
   ╚══════════════════════════════════════════════════════════════════╝
                                     │
                                     │ per-bar state: cash, shares, equity
                                     ▼
                          ┌──────────────────────────────────────┐
                          │  BacktestResult                       │
                          │  .equity, .positions, .weights,      │
                          │  .trades, .cash, .prices, .signals   │
                          └──────────────────────────────────────┘
```

## Inputs in detail

### `prices: dict[str, pd.DataFrame]`

```python
{
    "AAPL": pd.DataFrame({
        "open":   [...],   # float
        "high":   [...],   # float
        "low":    [...],   # float
        "close":  [...],   # float
        "volume": [...],   # int (or float)
    }, index=pd.DatetimeIndex),     # business days, ascending, tz-naive
    "MSFT": ...,
    "GOOG": ...,
}
```

All DataFrames must share the same index (date alignment done by `data.load` upstream).

### `strategy.generate_signals(prices) -> dict[str, pd.Series]`

```python
{
    "AAPL": pd.Series([0, 0, ..., 1, 1, -1, ...], dtype=int),  # values ∈ {-1, 0, +1}
    "MSFT": ...,
    "GOOG": ...,
}
```

Each Series is indexed by date, with values restricted to `{-1, 0, +1}` (validated by `validate_signals` in `backtester/strategy.py`).

### `portfolio_config: PortfolioConfig`

```python
@dataclass(frozen=True)
class PortfolioConfig:
    initial_capital: float = 100_000.0
    position_sizing: Literal["equal_weight", "vol_target", "fixed_fractional"] = "equal_weight"
    target_vol: float | None = None
    fixed_fraction: float = 0.10
    max_positions: int | None = None
    target_gross_exposure: float = 1.0     # cap on Σ|w|
    target_net_exposure: float = 1.0       # cap on |Σsign(w)·w|
    rebalance: Literal["on_signal", "daily", "weekly", "monthly"] = "on_signal"
```

### `cost_config: CostConfig`

```python
@dataclass(frozen=True)
class CostConfig:
    commission_per_share: float = 0.0
    min_commission_per_order: float = 0.0
    slippage_pct: float = 0.0
    borrow_rate_annual: float = 0.0
```

### `risk_config: RiskConfig`

```python
@dataclass(frozen=True)
class RiskConfig:
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    max_drawdown_pct: float | None = None
```

## Internal state arrays (one row per bar)

```python
n_bars = len(weights)
cash              # np.ndarray float64, shape (n_bars,)         — actual cash on hand
shares            # np.ndarray float64, shape (n_bars, n_tickers) — signed share counts
entry_prices      # np.ndarray float64, shape (n_bars, n_tickers) — fill price when position opened
trailing_highs    # np.ndarray float64, shape (n_bars, n_tickers) — running max(high)
trailing_lows     # np.ndarray float64, shape (n_bars, n_tickers) — running min(low)
equity            # np.ndarray float64, shape (n_bars,)         — mark-to-close portfolio value
```

Pre-extracted OHLC arrays aligned to `weights.index`:

```python
closes  # (n_bars, n_tickers) float64
opens   # (n_bars, n_tickers) float64
highs   # (n_bars, n_tickers) float64
lows    # (n_bars, n_tickers) float64
```

## Per-bar walkthrough

For each bar `i` (date = `weights.index[i]`):

### 1. State carried from previous bar

```python
prev_shares = shares[i - 1] if i > 0 else np.zeros(n_tickers)
prev_cash   = cash[i - 1]   if i > 0 else initial_capital
```

### 2. Portfolio value at open

```python
portfolio_value_at_open = prev_cash + float((prev_shares * opens[i]).sum())
```

This is the **budget** for sizing today's new orders. Holding positions are valued at today's open; cash is the prior bar's cash.

### 3. Rebalance gate

```python
target_weights = weights.iloc[i].values
prev_target_weights = weights.iloc[i - 1].values if i > 0 else np.zeros(n_tickers)
weights_changed = not np.allclose(target_weights, prev_target_weights)
```

If `weights_changed` is False, hold prior shares forward and skip the rest of the order flow.

### 4. Target shares (only if weights changed)

```python
target_value = target_weights * portfolio_value_at_open
valid = opens[i] > 0
target_shares = round(target_value / opens[i])   # int
target_shares = where(valid, target_shares, 0)
deltas = target_shares - prev_shares
```

### 5. Execute each non-zero delta

For each ticker `j` with `delta != 0`:

- `side = "buy"` if `delta > 0` else `"sell"`
- `fill_price, commission = apply_costs(abs(delta), side, open[i,j], cost_config)`
- `BUY`: `cash -= |delta| * fill_price + commission`. Clipped if insufficient cash.
- `SELL`: `cash += |delta| * fill_price - commission`. (Always credits proceeds — works for both close-long and open-short.)
- Append entry to `trade_log`.

### 6. Risk state tracking

```python
update_entry_state(positions, entry_prices, trailing_highs, trailing_lows,
                    high_today, low_today, open_today, date)
```

For each ticker:
- If position newly opened this bar → `entry_price = open_today`, `trailing_high = high_today`, `trailing_low = low_today`.
- If position open → preserve entry, advance `trailing_high = max(prev, high_today)`, `trailing_low = min(prev, low_today)`.
- If position closed → clear entry, trailing_high, trailing_low to NaN.

### 7. Short borrow accrual

For each ticker where `shares < 0`:

```python
cash -= abs(shares) * close * (borrow_rate_annual / 252)
```

### 8. Mark to close

```python
equity[i] = cash[i] + (shares[i] * closes[i]).sum()
```

This is the per-bar equity curve value.

### 9. Risk overlay (close-of-bar exits)

```python
apply_risk_overlay(positions, entry_prices, trailing_highs, trailing_lows,
                    closes_today, equity_so_far, risk_config)
```

Returns `(modified_positions, exit_reasons, halt_flag)`. For any ticker where a stop / take-profit / trailing-stop / max-drawdown fires:
- Force-close at today's close.
- Update cash: `cash += shares * close` (long exit) or `cash -= |shares| * close` (short cover).
- Reset entry / trailing state.
- Append exit row to `trade_log` with `reason` and `pnl`.

If max-drawdown triggers → `halt = True`, no new entries on subsequent bars.

### 10. Loop

Next bar.

## Output: `BacktestResult`

```python
@dataclass
class BacktestResult:
    strategy_name: str
    params: dict[str, object]
    period: tuple[pd.Timestamp, pd.Timestamp]
    tickers: list[str]

    # Time-series outputs, all indexed by date:
    equity: pd.Series                  # portfolio equity at each bar's close
    positions: pd.DataFrame            # shares held per ticker per date (signed)
    weights: pd.DataFrame              # target weights per ticker per date (post-lag, post-cadence)
    trades: pd.DataFrame               # entry/exit ledger
    cash: pd.Series                    # cash balance per date

    # Inputs passed through for downstream consumption:
    prices: dict[str, pd.DataFrame]    # original OHLCV
    signals: dict[str, pd.Series]      # raw signals

    benchmark_equity: pd.Series | None = None    # populated later by metrics/cli
    metrics: object | None = None                # populated later by metrics.compute
    portfolio_config: PortfolioConfig
```

### Trade log schema

Each row in `trades`:

```python
{
    "date":      pd.Timestamp,
    "ticker":    str,
    "shares":    int,                   # positive = buy, negative = sell
    "side":      "buy" | "sell",
    "fill_price": float,
    "commission": float,
    "reason":    "signal" | "stop_loss" | "take_profit" | "trailing_stop" | "max_drawdown",
    "pnl":       float,                # only populated for risk-forced exits; NaN for entries
}
```

## Sequence summary

```
prices ──┬──> signals ──> signal_df ──> weights ──> (lagged weights)
         │                  ▲                            │
         │                  │                            ▼
         │              validate_signals            [per-bar loop]
         │                                              │
         ├──────────────────────────────────────────────►│
         │                                              │
         └──────────────────────────────────────────────►│ opens, closes, highs, lows
                                                        │
                          initial_capital ──────────────►│
                                                        │
                                                        ▼
                                                   cash, shares, equity, trade_log
                                                        │
                                                        ▼
                                                   BacktestResult
```

## Key invariants

These must hold for any sane engine run:

1. **`cash[i]` only changes** on trade fills (commissions + slippage applied) and short borrow accrual — never on price moves of held shares.
2. **`equity[i] = cash[i] + Σ(holds × close[i])`** by construction.
3. **Longs have positive shares, shorts have negative shares.** No separate sell logic for opening vs closing shorts — the same `SELL` branch handles both.
4. **The rebalance gate** ensures no churn on price drift: a stable signal produces exactly one trade per signal change.
5. **Signal lag** ensures no lookahead: a signal computed using data up to and including bar N drives fills at bar N+1's open.
6. **First bar (i=0) has zero positions** because `weights.shift(1)` produces NaN → filled with 0.

## Where each downstream consumer reads from `BacktestResult`

```
BacktestResult
├── equity         ──> metrics.compute (returns/drawdown)
│                  ──> report.plot_charts (equity curve)
│                  ──> montecarlo.simulate (mark-to-open path)
│
├── positions      ──> metrics.compute (per-symbol P&L)
│
├── trades         ──> metrics.compute (win rate, profit factor)
│
├── cash           ──> report.print_summary (debug)
│
├── weights        ──> report.plot_charts (weight history)
│
├── prices         ──> montecarlo.simulate (per-position return draws)
│
└── signals        ──> report (debug / strategy introspection)
```