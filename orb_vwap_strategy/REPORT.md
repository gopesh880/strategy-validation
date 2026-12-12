# ORB + VWAP Backtest Report — Nifty 50 (and stock proxies)

All code lives in this folder: `data_utils.py`, `engine.py`, `metrics.py`,
`montecarlo.py`, `sweep.py`, `report_outputs.py`. Run `python3 sweep.py` to
regenerate `summary_all_combos.csv`, and `python3 report_outputs.py` to
regenerate the equity-curve PNGs and trade-log CSVs.

## 0. Data source and the honest limitation

Checked live against Yahoo Finance via `yfinance` on 2026-07-06: **15-minute
intraday history for NSE symbols is hard-capped at 60 calendar days**,
regardless of what date range is requested. Attempting to pull further back
returns Yahoo's own error: *"15m data not available ... The requested range
must be within the last 60 days."* This is a server-side limit on the free
endpoint, not a configuration issue.

Result: instead of the requested 2-3 years, the actual usable window is
**57 calendar days → 55 complete trading sessions** (2026-04-13 to
2026-07-03; the in-progress live session on the fetch date was dropped since
it lacks the full 25-bar session). **This is a materially small sample and
every number below should be read with that in mind.**

A second, equally important finding: **`^NSEI` (the Nifty 50 index itself)
reports zero volume on every 15-minute bar** in this data source — Yahoo
doesn't carry index turnover the way it does for a tradeable security (real
index "volume" would come from NIFTY futures/options turnover, a different
data feed not available here). Consequences:
- The **volume filter cannot be tested at all on the index** — with all
  volumes at zero, "volume ≥ Y × avg(previous volumes)" degenerates to
  "0 ≥ 0", always true, which would produce fake filtered results identical
  to no filter. We simply skip the volume grid for the index (9 combos run
  there instead of 90) rather than report meaningless numbers.
- **VWAP on the index falls back to a TWAP** (unweighted running average of
  typical price), flagged in code (`twap_fallback_used`) and in every output
  row.

Per your instructions, we therefore also backtested three liquid stock
proxies with genuine volume data over the same 55-day window: **RELIANCE,
HDFCBANK, ICICIBANK** (`.NS`, 15-min, yfinance). All four instruments share
the identical 55-trading-day window, so comparisons between them are
apples-to-apples in time, even though the sample is short.

## 1. Strategy logic (plain language, matches the code in `engine.py`)

- **Opening range**: only the 09:15-09:30 candle's high/low, reset daily.
- **VWAP**: cumulative typical-price×volume / cumulative volume from 09:15,
  reset daily (TWAP fallback for the index, as above).
- **Entry** (checked candle-by-candle from 09:30 to 15:00 close):
  - LONG: close > OR_high × (1+X) **and** close > VWAP.
  - SHORT: close < OR_low × (1−X) **and** close < VWAP.
  - Optional volume filter: candle volume ≥ Y × mean(volume of the preceding
    Z candles, same day only).
- **One trade per day per direction**: the first valid long signal is the
  only long taken that day; the first valid short signal is the only short
  taken that day. A long *and* a short can both occur on the same day
  (sequentially, since you're flat between them) — the "one trade" rule is
  scoped per direction, not per day. Every extra signal skipped because its
  direction was already used is logged as a "second breakout" event.
- **Stop-loss**: opposite side of the opening range plus a fixed 0.05% buffer
  (held constant — only threshold X, volume filter, and target type are
  swept, to keep the grid from exploding combinatorially).
- **Target**: 1.5R, 2R, or previous day's high/low (falls back to 2R,
  logged, when there's no usable prior-day level).
- **Position size**: risk 1.5% of current (compounding) equity per trade.
- **Mandatory square-off**: any open position is closed at the 15:15 candle's
  **open** price, standing in for a 15:15 IST MIS auto square-off, regardless
  of where stop/target sit.
- Assumptions flagged in code: entry fills at the signal candle's close;
  stop/target fill at the exact touched price (no gap-through slippage);
  if a candle touches both stop and target, the stop is assumed to win
  (conservative).

## 2. Parameter sweep — 279 combinations tested, not one cherry-picked run

Grid: threshold X ∈ {0%, 0.05%, 0.10%} × volume filter ∈ {none, 1.2×/1.5×/2.0×
over 5/10/20 candles} × target ∈ {1.5R, 2R, prevday} = 90 combos per stock,
9 combos for the index (volume grid skipped there) → **279 total combos**,
saved in full in [summary_all_combos.csv](summary_all_combos.csv).

**Headline, uncherrypicked result: on the actual Nifty 50 index, every single
one of the 9 testable configurations lost money and underperformed
buy-and-hold.**

| Instrument | Best Sharpe found | Total return (best config) | Buy & hold return (same window) |
|---|---|---|---|
| **NIFTY50 (index)** | **−1.13** (all 9 configs negative) | **−6.1%** | **+2.8%** |
| RELIANCE | +3.30 | +7.8% | −1.4% |
| HDFCBANK | +2.02 | +4.6% | +1.1% |
| ICICIBANK | +0.50 | +0.8% | +8.7% |

Only the stock proxies show any positive Sharpe, and the magnitude clearly
depends on which stock — this is exactly the kind of instrument-dependence
you'd expect from noise-mining a 55-day sample across 279 combos, not from a
robust, transferable edge. See §6 for the overfitting math.

## 3. Best-performing parameter set (Sharpe-ranked, ≥15 trades, across all 279 combos)

**RELIANCE.NS, threshold X = 0%, volume filter = 2.0× over 5 candles, target
= previous day's high/low.**

| Metric | Value |
|---|---|
| Total trades | 40 |
| Win rate | 42.5% |
| Avg R multiple | +0.128R |
| Avg winning trade | +0.55R |
| Avg losing trade | −0.18R |
| Total return | +7.84% (₹100,000 → ₹107,839) |
| Max drawdown | −2.21% |
| Sharpe ratio (annualized, daily-return basis) | 3.30 |
| Trades per week | **3.64** |
| "Second breakout" signals skipped (direction already used that day) | 5 |
| Prevday-target fallbacks to 2R (no usable prior-day level) | 19 of 40 |

**On trade frequency**: 3.6 trades/week across ~55 days is roughly
1 trade every 1.4 trading days — this is a **real but modest** setup
frequency, not a daily guarantee, and roughly half the "prevday" targets
(19/40) had to fall back to 2R because the prior day's high/low wasn't a
usable level. If you were hoping for a daily setup, temper that expectation.

Equity curve: [best_stock_equity_curve.png](best_stock_equity_curve.png).
Full trade log: [best_stock_trade_log.csv](best_stock_trade_log.csv).

For contrast, the least-bad index-only config (0% threshold, no volume
filter, 2R target) is in [best_index_equity_curve.png](best_index_equity_curve.png)
and [best_index_trade_log.csv](best_index_trade_log.csv) — 74 trades, −6.1%
return, Sharpe −1.13, max drawdown −14.1%.

## 4. Monte Carlo significance testing (2,000 draws each)

Two different questions, run on the best config above (RELIANCE):

**(a) Bootstrap resampling** — resample the 40 observed R-multiples with
replacement, 2,000 times, replayed through the same compounding position
sizing. This asks: "given the trades we actually saw, how much does the
result depend on which specific ones happened to occur?"
- Mean bootstrap return: +7.67% (close to the observed +7.84%, as expected)
- 90% interval: **[−0.5%, +16.3%]**
- P(bootstrap return ≤ 0%) = **6.3%**
- P(bootstrap return ≤ buy-and-hold's −1.4%) = **3.5%**

**(b) Fair-game null** — simulate 40 coin-flip (p=0.5) trades, 2,000 times,
using the strategy's *own* average win-R (+0.55) and loss-R (−0.18)
magnitudes (i.e. same reward:risk shape, zero directional skill). This asks:
"is there evidence of real predictive edge, or could the same R:R structure
alone produce this?"
- Mean null-world return: **+11.5%** — *higher* than the strategy's actual
  +7.84%.
- **p-value vs random = 0.87** (fraction of null draws ≥ observed return)

**This is the most important finding in the whole exercise: the result is
NOT statistically significant against a fair coin flip with the same
risk:reward structure.** The reason is visible in the numbers themselves —
the strategy's realized 42.5% win rate is *worse* than a 50/50 coin flip,
and the positive total return comes almost entirely from the reward:risk
skew (winners average 0.55R, losers average −0.18R, roughly a 3:1 ratio)
rather than from the entry signal correctly picking direction. A random
entry with that same stop/target shape would have done at least as well.
So while the strategy did modestly beat buy-and-hold in this window
(bootstrap p=0.035 for that specific comparison), it did **not** demonstrate
skill beyond what its own risk:reward structure would produce by chance.

The index config (−6.1% return) unsurprisingly shows no significance either
direction (p vs random = 0.72, p vs buy-and-hold underperformance = 0.80) —
it's a straightforward loser, not a "close call."

## 5. Realistic trading costs (not modeled above — here's the rough impact)

No brokerage, STT, or slippage is included in any number above. Rough,
order-of-magnitude estimate for NSE intraday (MIS) equity trades at a
typical discount broker:

- Brokerage: ~₹20 flat or 0.03% per executed order (whichever lower) → say
  ₹20-40 round trip.
- STT: 0.025% of turnover on the **sell** leg only (intraday equity).
- Exchange transaction charges + SEBI fee + stamp duty: ~0.01% combined.
- GST (18%) on brokerage + exchange charges: small.
- Slippage: realistically 0.02-0.10% per leg on liquid large-caps, more on
  the actual breakout candle where spreads can widen — call it 0.05-0.15%
  round trip as a rough band.

**Total round-trip cost ≈ 0.15%-0.30% of trade notional.** In the best
config found, the average stop distance (risk per trade) was **~1.37% of
entry price**. That means realistic costs eat roughly **0.10R-0.20R per
trade** — against an average *realized* edge of only **+0.128R per trade**.
**Costs alone could plausibly wipe out most or all of the already-thin edge
found here**, even before touching the fact that the edge wasn't
statistically significant to begin with. This is not a small caveat; it's
close to the whole ballgame at this trade size.

## 6. Overfitting / multiple-comparisons risk — please read this before acting on §3

**279 parameter combinations were tested across 4 instruments, with no
correction for multiple comparisons**, on a sample of only 55 trading days.
That combination is exactly the recipe for finding a "best" result that
looks good by chance:
- With 279 independent-ish tries, even pure noise would be expected to throw
  up several configs with Sharpe > 2 just from sampling variability.
- The fact that the "best" config (RELIANCE) failed the fair-game null test
  (§4b, p=0.87) while still ranking #1 by Sharpe across 279 combos is itself
  evidence that Sharpe-ranking a small, wide grid on a short sample is
  picking up variance, not edge.
- The instrument-dependence (index: uniformly negative; RELIANCE: best;
  HDFCBANK: middling; ICICIBANK: near-breakeven despite a 61% win rate) is
  consistent with parameter/instrument combinations fitting to idiosyncratic
  noise in this specific 11-week window rather than a transferable pattern.

**Bottom line**: with the data available, this backtest cannot distinguish
the strategy's apparent edge from noise. A meaningful test would need (a) a
much longer intraday history (paid data vendor — Zerodha Kite Connect
historical API, Global Datafeeds, TrueData, etc. — since free sources cap at
60 days), (b) a pre-registered parameter set rather than a post-hoc "best of
279", and (c) out-of-sample validation on a period not used for selection.

## 7. Files in this folder

| File | Contents |
|---|---|
| `data_utils.py` | Data fetch/cache, IST conversion, session filtering |
| `engine.py` | Core ORB+VWAP backtest engine |
| `metrics.py` | Win rate, Sharpe, drawdown, trades/week |
| `montecarlo.py` | Bootstrap + fair-game null simulations |
| `sweep.py` | 279-combo parameter grid runner |
| `report_outputs.py` | Equity curves, trade log CSV export |
| `summary_all_combos.csv` | All 279 combo results, every metric |
| `best_stock_trade_log.csv` | Full trade log, best config (RELIANCE) |
| `best_index_trade_log.csv` | Full trade log, best index-only config |
| `best_stock_equity_curve.png` / `best_index_equity_curve.png` | Strategy vs buy-and-hold |
| `data_cache/*.csv` | Raw cached 15m OHLCV per instrument |
