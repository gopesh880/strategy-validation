"""
Sweeps the parameter grid requested:
  (a) bias-filtered vs unfiltered
  (b) sweep threshold 0.05% / 0.1% / 0.2%, reclaim window N = 1 / 2 / 3
  (c) target mode: fixed 1:2R, fixed 1:3R, opposite-side-of-Asian-range

Swing detection window (K) and fib entry window (M) are held fixed at
sensible defaults (5 candles each = 75 minutes on the 15m series) since the
prompt didn't ask those to be grid dimensions -- gridding everything at once
would produce hundreds of cells with too few trades each to say anything.
"""
import pandas as pd

from backtest import assign_stop_target, compute_stats, simulate_trades
from signals import build_setups, compute_4h_ema200, compute_asian_ranges, detect_sweeps

SWING_K = 5
ENTRY_M = 5
BUFFER_PCT = 0.05
INITIAL_EQUITY = 10_000.0

THRESHOLDS = [0.05, 0.1, 0.2]
RECLAIM_NS = [1, 2, 3]
TARGET_MODES = ["R2", "R3", "asian_range"]
BIAS_OPTIONS = [True, False]


def run_grid(df15: pd.DataFrame, df4h: pd.DataFrame):
    asian_ranges = compute_asian_ranges(df15)
    ema4h = compute_4h_ema200(df4h)
    start, end = df15.index[0], df15.index[-1]

    rows = []
    cache = {}  # (threshold, reclaim_n) -> setups (before stop/target assignment)

    for threshold in THRESHOLDS:
        for reclaim_n in RECLAIM_NS:
            sweeps = detect_sweeps(df15, asian_ranges, threshold, reclaim_n)
            setups = build_setups(df15, sweeps, ema4h, SWING_K, ENTRY_M)
            n_reclaimed = sum(1 for e in sweeps if e.reclaimed)
            n_failed = sum(1 for e in sweeps if not e.reclaimed)
            n_filled = sum(1 for s in setups if s.status == "filled")
            n_missed = sum(1 for s in setups if s.status != "filled")
            cache[(threshold, reclaim_n)] = (setups, n_reclaimed, n_failed, n_filled, n_missed)

            for target_mode in TARGET_MODES:
                sized = assign_stop_target(setups, BUFFER_PCT, target_mode)
                for use_bias in BIAS_OPTIONS:
                    trade_log = simulate_trades(df15, sized, use_bias, INITIAL_EQUITY)
                    stats = compute_stats(trade_log, INITIAL_EQUITY, start, end)
                    rows.append({
                        "threshold_pct": threshold, "reclaim_n": reclaim_n,
                        "target_mode": target_mode, "bias_filter": use_bias,
                        "sweeps_reclaimed": n_reclaimed, "sweeps_failed_reclaim": n_failed,
                        "setups_filled": n_filled, "setups_missed": n_missed,
                        **stats,
                    })

    summary = pd.DataFrame(rows)
    return summary, cache


def log_sweeps_sample(df15, threshold=0.1, reclaim_n=2, n_sample=20):
    """Convenience: dump a sample of detected sweeps (both reclaimed and
    failed) for manual chart spot-checking."""
    asian_ranges = compute_asian_ranges(df15)
    sweeps = detect_sweeps(df15, asian_ranges, threshold, reclaim_n)
    rows = [{
        "side": e.side, "day": e.day, "breach_time": e.breach_time,
        "reclaim_time": e.reclaim_time, "sweep_extreme": e.sweep_extreme,
        "asian_high": e.asian_high, "asian_low": e.asian_low, "reclaimed": e.reclaimed,
    } for e in sweeps]
    df = pd.DataFrame(rows)
    return df.sample(min(n_sample, len(df)), random_state=42).sort_values("breach_time")
