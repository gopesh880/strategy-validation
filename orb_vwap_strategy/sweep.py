"""
Parameter sweep across breakout threshold (X), volume filter (Y, Z or none),
and target type, run separately for each instrument.

NOTE: ^NSEI (the index) has zero reported volume in every 15m bar (see
data_utils.py). A volume filter computed on an all-zero series is not a real
filter -- "volume >= Y * avg(preceding volumes)" degenerates to "0 >= 0",
which is trivially true for every candle. Running it would silently produce
fake-looking "volume-filtered" results that are actually identical to the
no-filter case. So for the index we ONLY run the no-volume-filter configs
(3 thresholds x 3 targets = 9 combos) and skip the volume grid entirely --
this is a data limitation, not a design choice, and is called out in the
final report.
"""
import itertools
import pandas as pd
import numpy as np

import data_utils
import engine
import metrics

THRESHOLDS = [0.0, 0.0005, 0.0010]          # 0%, 0.05%, 0.10%
VOLUME_YS = [1.2, 1.5, 2.0]
VOLUME_ZS = [5, 10, 20]
TARGET_TYPES = ["1.5R", "2R", "prevday"]

MIN_TRADES_FOR_RANKING = 15  # avoid ranking configs with too few trades to mean anything


def build_grid(has_volume):
    vol_filters = [None]
    if has_volume:
        vol_filters += [(y, z) for y in VOLUME_YS for z in VOLUME_ZS]
    return list(itertools.product(THRESHOLDS, vol_filters, TARGET_TYPES))


def run_sweep(data, force_refresh_cache=False):
    rows = []
    trade_cache = {}  # (instrument, combo) -> trades list, for reuse when reporting best config

    for name, df in data.items():
        has_volume = bool((df["Volume"] > 0).any())
        grid = build_grid(has_volume)
        bh_return = metrics.buy_and_hold_return_pct(_full_session_frame(df))

        for (thresh, vol_filter, target_type) in grid:
            trades, daily_eq, extra = engine.run_backtest(
                df, threshold_pct=thresh, vol_filter=vol_filter, target_type=target_type)
            m = metrics.compute_metrics(trades, daily_eq, engine.DEFAULT_INITIAL_EQUITY, extra)
            row = dict(
                instrument=name,
                threshold_pct=thresh,
                vol_filter=("none" if vol_filter is None else f"{vol_filter[0]}x/{vol_filter[1]}c"),
                target_type=target_type,
                buy_and_hold_return_pct=bh_return,
                **m,
            )
            rows.append(row)
            trade_cache[(name, thresh, vol_filter, target_type)] = (trades, daily_eq)

    summary = pd.DataFrame(rows)
    return summary, trade_cache


def _full_session_frame(df):
    """Drop the (possibly) incomplete last day the same way engine.py does,
    so buy-and-hold is measured over exactly the same window as the backtest."""
    complete_dates = []
    df2 = df.copy()
    df2["date"] = df2.index.normalize()
    df2["time"] = df2.index.strftime("%H:%M")
    for date, day_df in df2.groupby("date"):
        if set(day_df["time"]) >= set(engine.SESSION_TIMES):
            complete_dates.append(date)
    return df2[df2["date"].isin(complete_dates)]


def pick_best(summary, min_trades=MIN_TRADES_FOR_RANKING):
    eligible = summary[summary["n_trades"] >= min_trades].copy()
    if eligible.empty:
        eligible = summary.copy()  # relax constraint if nothing clears the bar
    eligible = eligible.sort_values("sharpe", ascending=False)
    return eligible.iloc[0]


if __name__ == "__main__":
    data = data_utils.fetch_all()
    summary, trade_cache = run_sweep(data)
    summary.to_csv("summary_all_combos.csv", index=False)
    print(f"Total combos run: {len(summary)}")
    print(summary.sort_values("sharpe", ascending=False).head(15).to_string())
    best = pick_best(summary)
    print("\nBest config (Sharpe-ranked, min", MIN_TRADES_FOR_RANKING, "trades):")
    print(best)
