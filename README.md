# Strategy Validation: Backtesting with Monte Carlo Significance Testing

Two intraday strategies, backtested and then stress-tested with Monte Carlo methods. The question in each case was **"is there a real edge, or is this noise?"** Both answers came back "noise", so both strategies were rejected instead of being tuned until they looked good.

| Strategy | Market | Data | Grid tested | Result |
|---|---|---|---|---|
| [ORB + VWAP](orb_vwap_strategy/) | NIFTY 50, RELIANCE, HDFCBANK, ICICIBANK | 15-min, 55 trading days | 279 parameter combinations | Best config Sharpe 3.3, but **fair-game p = 0.87**. Rejected |
| [Asian Sweep + Fibonacci](asian_sweep_fib_strategy/) | BTC/USDT | 15-min, 766 days, 393 trades | 54 parameter combinations | **−70% return, p = 0.91**. Rejected |

## Validation methods

- **Bootstrap resampling** of realised trades (2,000–5,000 draws): how much does the result depend on which trades happened to occur?
- **Fair-game null**: random entries with the strategy's own risk:reward. Does the entry signal add anything beyond the stop/target shape?
- **Order-shuffle drawdown paths** (2,000 runs): the range of drawdowns the same trades could have produced.
- **Parameter sensitivity scans**: is performance stable across neighbouring parameters, or a lucky spike?
- **Multiple-comparisons check**: picking the best of 279 configs inflates results, and this is accounted for in the conclusions.
- **Transaction-cost estimate** for NSE intraday (0.15–0.30% round trip) against the measured edge.

## Key findings

- **ORB + VWAP:** every one of the 9 testable configurations on the NIFTY 50 index lost money. The best stock config (RELIANCE) won only 42.5% of its trades. Its profit came from the 3:1 reward:risk shape, not from the entry signal, and random entries with the same shape did better on average. Realistic costs (~0.10–0.20R per trade) would also erase its +0.128R average edge. Full write-up: [`orb_vwap_strategy/REPORT.md`](orb_vwap_strategy/REPORT.md).
- **Asian Sweep + Fibonacci:** 13.5% win rate and −70% total return, against −6.1% for buy-and-hold over the same window. Across all 54 grid cells the average R stayed negative (−0.44 to −0.16), so no parameter choice rescues it. Full output: [`asian_sweep_fib_strategy/output/report.txt`](asian_sweep_fib_strategy/output/report.txt).

## Limitations

- Free Yahoo Finance 15-min NSE data is capped at 60 days, so the ORB sample is short.
- The NIFTY 50 index has no volume on Yahoo, so VWAP falls back to TWAP there (flagged in the code).
- Fills are assumed at the signal candle's close. When a candle touches both the stop and the target, the stop is assumed to fill first.

## Run it

```bash
pip install -r requirements.txt
cd orb_vwap_strategy && python3 sweep.py && python3 report_outputs.py
cd ../asian_sweep_fib_strategy && python3 main.py
```

Price data is downloaded on first run (yfinance / ccxt) and cached locally in `data_cache/`, which is not committed.

*For research and education only. Not financial advice.*
