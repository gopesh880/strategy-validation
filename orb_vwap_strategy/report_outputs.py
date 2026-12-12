"""Builds the final deliverables: equity curve plots, trade log CSVs, and the
Monte Carlo report for (a) the best overall config found in the sweep (a stock
proxy) and (b) the best config on the actual NIFTY50 index, so the contrast
between the two is visible rather than hidden."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import data_utils
import engine
import metrics
import montecarlo
import sweep

OUT_DIR = "."


def build_equity_curve(df, daily_eq, initial_equity, label, fname):
    full_df = sweep._full_session_frame(df)
    # buy-and-hold equity curve: normalize to initial_equity at day-1 open
    daily_close = full_df.groupby(full_df["date"])["Close"].last()
    day1_open = full_df.groupby(full_df["date"])["Open"].first().iloc[0]
    bh_equity = (daily_close / day1_open) * initial_equity

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(daily_eq.index, daily_eq["equity"], label=f"{label} (ORB+VWAP strategy)", linewidth=2)
    ax.plot(bh_equity.index, bh_equity.values, label=f"{label} (Buy & Hold)", linewidth=2, linestyle="--")
    ax.axhline(initial_equity, color="gray", linewidth=0.8, linestyle=":")
    ax.set_title(f"Equity Curve: ORB+VWAP vs Buy & Hold -- {label}")
    ax.set_ylabel("Equity (INR, hypothetical)")
    ax.set_xlabel("Date")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print(f"Saved {fname}")


def export_trade_log(trades, fname):
    if not trades:
        print(f"No trades to export for {fname}")
        return
    tdf = pd.DataFrame(trades)
    cols = ["date", "direction", "entry_time", "entry_price", "exit_time", "exit_price",
            "exit_reason", "sl", "target", "r_multiple", "pnl", "equity_after"]
    tdf = tdf[cols]
    tdf.to_csv(fname, index=False)
    print(f"Saved {fname} ({len(tdf)} trades)")


def run_for_config(data, instrument, threshold_pct, vol_filter, target_type, label, prefix):
    df = data[instrument]
    trades, daily_eq, extra = engine.run_backtest(df, threshold_pct=threshold_pct,
                                                    vol_filter=vol_filter, target_type=target_type)
    m = metrics.compute_metrics(trades, daily_eq, engine.DEFAULT_INITIAL_EQUITY, extra)
    bh = metrics.buy_and_hold_return_pct(sweep._full_session_frame(df))

    build_equity_curve(df, daily_eq, engine.DEFAULT_INITIAL_EQUITY, label, f"{prefix}_equity_curve.png")
    export_trade_log(trades, f"{prefix}_trade_log.csv")

    mc_report, boot_returns, null_returns = montecarlo.significance_report(
        trades, engine.DEFAULT_INITIAL_EQUITY, engine.DEFAULT_RISK_PCT,
        m["total_return_pct"], bh, n_draws=2000)

    return dict(instrument=instrument, threshold_pct=threshold_pct, vol_filter=vol_filter,
                target_type=target_type, metrics=m, buy_and_hold_return_pct=bh,
                mc_report=mc_report, trades=trades)


if __name__ == "__main__":
    data = data_utils.fetch_all()

    # Best overall (Sharpe-ranked, >=15 trades) -- turns out to be a stock proxy.
    best_stock = run_for_config(data, "RELIANCE", 0.0, (2.0, 5), "prevday",
                                 "RELIANCE (best overall config)", "best_stock")
    print("\n=== BEST STOCK CONFIG ===")
    import pprint
    pprint.pprint(best_stock["metrics"])
    pprint.pprint(best_stock["mc_report"])

    # Best config specifically on the NIFTY50 index itself (least-bad of the 9
    # no-volume-filter combos -- all 9 were net losers, shown for honesty).
    best_index = run_for_config(data, "NIFTY50", 0.0, None, "2R",
                                 "NIFTY50 (best of index-only configs)", "best_index")
    print("\n=== BEST INDEX CONFIG (still a net loser) ===")
    pprint.pprint(best_index["metrics"])
    pprint.pprint(best_index["mc_report"])
