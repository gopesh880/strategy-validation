"""
End-to-end runner: fetch data -> grid search -> pick best cell -> detailed
backtest -> Monte Carlo significance tests -> plots -> CSV exports -> a
plain-text honest summary (including overfitting/sample-size caveats).

Run with: python3 main.py
Outputs land in ./output/
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import assign_stop_target, compute_stats, equity_curve_daily, simulate_trades
from data import fetch_ohlcv_range, resample
from grid_search import BUFFER_PCT, ENTRY_M, INITIAL_EQUITY, SWING_K, log_sweeps_sample, run_grid
from monte_carlo import (bootstrap_resample, buy_and_hold_return, compare_to_buy_and_hold,
                          fair_game_null, order_shuffle_drawdown)
from signals import build_setups, compute_4h_ema200, compute_asian_ranges, detect_sweeps

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)
MIN_TRADES_FOR_SELECTION = 30  # ignore cells too small to mean anything when picking "best"


def pick_best(summary: pd.DataFrame) -> pd.Series:
    eligible = summary[summary["total_trades"] >= MIN_TRADES_FOR_SELECTION].copy()
    pool = eligible if len(eligible) else summary
    return pool.sort_values(["avg_r", "sharpe_ratio"], ascending=False).iloc[0]


def overfitting_scan(summary: pd.DataFrame):
    """How much does avg_r swing across neighboring parameter values? Large
    swings for a small change in threshold/N/target/bias = fragile result,
    i.e. a warning sign of overfitting rather than a real edge."""
    lines = []
    for col in ["threshold_pct", "reclaim_n", "target_mode", "bias_filter"]:
        grp = summary.groupby(col)["avg_r"].agg(["mean", "std", "min", "max"])
        lines.append(f"\nSensitivity of avg_r to `{col}`:\n{grp.to_string()}")
    overall_std = summary["avg_r"].std()
    overall_range = summary["avg_r"].max() - summary["avg_r"].min()
    lines.append(f"\nOverall avg_r across all 54 cells: std={overall_std:.3f}, "
                 f"range=[{summary['avg_r'].min():.3f}, {summary['avg_r'].max():.3f}]")
    return "\n".join(lines)


def main():
    print("Fetching data...")
    df15 = fetch_ohlcv_range()
    df4h = resample(df15, "4h")
    start, end = df15.index[0], df15.index[-1]
    print(f"15m candles: {len(df15)}  range: {start} -> {end}")

    print("Running parameter grid (54 combinations)...")
    summary, cache = run_grid(df15, df4h)
    summary_path = os.path.join(OUT_DIR, "grid_search_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Grid summary written to {summary_path}")

    best = pick_best(summary)
    print("\n=== Best parameter set (by avg R, min 30 trades) ===")
    print(best.to_string())

    # --- Rebuild detailed trade log for the winning combo ---
    threshold, reclaim_n = best["threshold_pct"], int(best["reclaim_n"])
    target_mode, use_bias = best["target_mode"], bool(best["bias_filter"])
    setups, n_reclaimed, n_failed, n_filled, n_missed = cache[(threshold, reclaim_n)]
    sized = assign_stop_target(setups, BUFFER_PCT, target_mode)
    trade_log = simulate_trades(df15, sized, use_bias, INITIAL_EQUITY)
    stats = compute_stats(trade_log, INITIAL_EQUITY, start, end)

    trade_log_path = os.path.join(OUT_DIR, "trade_log.csv")
    trade_log.to_csv(trade_log_path, index=False)
    print(f"\nTrade log ({len(trade_log)} trades) written to {trade_log_path}")

    # --- Sweep sample for manual spot-checking ---
    sweep_sample = log_sweeps_sample(df15, threshold, reclaim_n, n_sample=20)
    sweep_sample_path = os.path.join(OUT_DIR, "sweep_sample_20.csv")
    sweep_sample.to_csv(sweep_sample_path, index=False)
    print(f"20-row sweep sample written to {sweep_sample_path}")

    # --- Monte Carlo ---
    print("\nRunning Monte Carlo simulations...")
    mc_order = order_shuffle_drawdown(trade_log, INITIAL_EQUITY, 1.5, n_sims=2000)
    mc_boot = bootstrap_resample(trade_log, INITIAL_EQUITY, 1.5, n_sims=5000)
    mc_fair = fair_game_null(trade_log, INITIAL_EQUITY, 1.5, n_sims=5000)
    bh_return = buy_and_hold_return(df15, start, end)
    mc_bh = compare_to_buy_and_hold(mc_boot, bh_return)

    # --- Equity curve plot: strategy vs buy-and-hold ---
    strat_eq = equity_curve_daily(trade_log, INITIAL_EQUITY, start, end)
    bh_eq = INITIAL_EQUITY * (df15["close"].reindex(strat_eq.index, method="ffill") / df15["close"].iloc[0])

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(strat_eq.index, strat_eq.values, label="Strategy (best combo)", color="tab:blue")
    ax.plot(bh_eq.index, bh_eq.values, label="Buy & Hold BTC/USD", color="tab:orange")
    ax.set_title("Asian Sweep + Fibonacci Retracement -- Equity Curve vs Buy & Hold")
    ax.set_ylabel("Equity in USD (starting balance: 10,000)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    plot_path = os.path.join(OUT_DIR, "equity_curve.png")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"Equity curve plot written to {plot_path}")

    # --- Written report ---
    report_lines = []
    report_lines.append("ASIAN SWEEP + FIBONACCI RETRACEMENT -- BACKTEST REPORT")
    report_lines.append("=" * 60)
    report_lines.append(f"Data: BTC/USDT, 15m primary resolution (resampled to 1h/4h), "
                         f"{start} -> {end} ({(end-start).days} days)")
    report_lines.append(f"\nBest parameter set selected (min {MIN_TRADES_FOR_SELECTION} trades, ranked by avg R):")
    report_lines.append(f"  sweep threshold: {threshold}%   reclaim window N: {reclaim_n}")
    report_lines.append(f"  target mode: {target_mode}   bias filter (4h EMA200): {use_bias}")
    report_lines.append(f"  swing window K={SWING_K}, entry window M={ENTRY_M}, stop buffer={BUFFER_PCT}%")

    report_lines.append("\n--- Performance ---")
    for k, v in stats.items():
        report_lines.append(f"  {k}: {v}")

    report_lines.append("\n--- Monte Carlo: order shuffle (path/drawdown risk) ---")
    report_lines.append(f"  Final return is order-invariant: {mc_order['return_is_order_invariant']} "
                         f"(expected -- compounding fixed % returns is commutative; only the PATH changes)")
    report_lines.append(f"  Max drawdown across 2000 reorderings: "
                         f"mean={mc_order['max_drawdowns'].mean()*100:.1f}%, "
                         f"worst={mc_order['max_drawdowns'].min()*100:.1f}%, "
                         f"best={mc_order['max_drawdowns'].max()*100:.1f}%  "
                         f"(actual observed max DD: {stats['max_drawdown_pct']:.1f}%)")

    report_lines.append("\n--- Monte Carlo: bootstrap resample of realized trades (5000 draws) ---")
    report_lines.append(f"  Observed mean R: {mc_boot['observed_mean_r']:.4f}")
    report_lines.append(f"  P(bootstrapped mean R <= 0) = {mc_boot['p_value_no_edge']:.4f}  "
                         f"(this is effectively the p-value that the edge is real vs zero)")

    report_lines.append("\n--- Monte Carlo: fair-game null (same R:R structure, no-edge win probability) ---")
    report_lines.append(f"  P(fair-game total return >= observed) = {mc_fair['p_value_return_vs_fair_game']:.4f}")
    report_lines.append(f"  P(fair-game mean R >= observed mean R) = {mc_fair['p_value_mean_r_vs_fair_game']:.4f}")
    report_lines.append(f"  (low p-value = strategy beats a coin-flip trader using the same risk:reward structure "
                         f"more often than chance would predict)")

    report_lines.append("\n--- Buy & Hold comparison ---")
    report_lines.append(f"  Buy & hold return over same window: {bh_return*100:.1f}%")
    report_lines.append(f"  Strategy total return: {stats['total_return_pct']:.1f}%")
    report_lines.append(f"  P(bootstrapped strategy return > buy&hold) = {mc_bh['p_bootstrap_beats_buy_and_hold']:.4f}")

    report_lines.append("\n--- Overfitting / robustness scan across all 54 grid cells ---")
    report_lines.append(overfitting_scan(summary))

    report_lines.append("\n--- LIMITATIONS (read this before trusting any of the above) ---")
    report_lines.append(f"""
  1. Sample size: the winning combo produced {stats['total_trades']} trades over
     {(end-start).days} days. Standard rule of thumb wants several hundred trades
     before Sharpe/win-rate estimates stabilize; treat anything under ~100 as a
     rough sketch of behavior, not a reliable expectancy estimate.
  2. Multiple comparisons: 54 parameter combinations were tested and the best
     one by avg_r was hand-picked. Even with zero real edge, picking the max of
     54 noisy estimates is expected to look better than the population average
     purely by chance ("selection bias" / data snooping). The fair-game p-value
     above is computed only for the SELECTED combo -- it does not correct for
     having searched 54 combos to find it. A stricter read would apply a
     Bonferroni-style correction (divide the significance threshold by 54).
  3. See the sensitivity table above: if avg_r swings wildly between adjacent
     threshold/N values, that is a direct sign the "best" cell is fragile
     (curve-fit to this particular slice of history) rather than a stable edge.
  4. This backtest assumes fills exactly at the fib zone midpoint and exact
     stop/target prices with no slippage, fees, or funding costs -- all of
     which would make real trading results worse than shown here.
  5. Single symbol, single exchange (Binance spot), single ~2-year regime.
     No out-of-sample / walk-forward validation was performed here -- the
     entire history was used for both parameter selection and evaluation.
""")

    report_text = "\n".join(report_lines)
    report_path = os.path.join(OUT_DIR, "report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\nFull report written to {report_path}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
