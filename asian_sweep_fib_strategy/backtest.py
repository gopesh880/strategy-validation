"""
Risk management, trade simulation, and performance statistics.

Position sizing: always risk 1.5% of current equity per trade (compounding).
R-multiple accounting means the strategy's expectancy is independent of
account size; equity/Sharpe/drawdown convert R multiples into dollar terms
using the 1.5% risk sizing so they're comparable to buy-and-hold.
"""
import numpy as np
import pandas as pd

RISK_PCT_PER_TRADE = 1.5  # % of equity risked per trade
DEFAULT_BUFFER_PCT = 0.05  # stop buffer beyond sweep extreme, % of price


def assign_stop_target(setups, buffer_pct=DEFAULT_BUFFER_PCT, target_mode="R2"):
    """Attach stop/target/risk to each filled setup. target_mode in
    {'R2', 'R3', 'asian_range'}. Setups where the resulting risk is zero/negative
    or the target ends up on the wrong side of entry are marked invalid."""
    out = []
    for s in setups:
        if s.status != "filled":
            continue
        buffer = s.entry_price * (buffer_pct / 100.0)
        if s.side == "long":
            stop = s.sweep_extreme - buffer
            risk = s.entry_price - stop
            if target_mode == "R2":
                target = s.entry_price + 2 * risk
            elif target_mode == "R3":
                target = s.entry_price + 3 * risk
            elif target_mode == "asian_range":
                target = s.asian_high
            else:
                raise ValueError(target_mode)
            valid = risk > 0 and target > s.entry_price
        else:
            stop = s.sweep_extreme + buffer
            risk = stop - s.entry_price
            if target_mode == "R2":
                target = s.entry_price - 2 * risk
            elif target_mode == "R3":
                target = s.entry_price - 3 * risk
            elif target_mode == "asian_range":
                target = s.asian_low
            else:
                raise ValueError(target_mode)
            valid = risk > 0 and target < s.entry_price

        s.stop = stop
        s.target = target
        s.risk = risk
        s.valid = valid
        out.append(s)
    return out


def simulate_trades(df15: pd.DataFrame, setups, use_bias_filter: bool,
                     initial_equity=10_000.0, risk_pct=RISK_PCT_PER_TRADE):
    """Walk each valid, (optionally bias-passing) setup forward on 15m bars to
    find whether the stop or target is hit first. Only one position open at a
    time -- a setup starting before the previous trade closed is skipped
    (can't be in two trades on one hypothetical account simultaneously).

    If both stop and target fall inside the same 15m candle's [low, high]
    range, we conservatively assume the stop was hit first.
    """
    idx = df15.index
    highs = df15["high"].to_numpy()
    lows = df15["low"].to_numpy()
    closes = df15["close"].to_numpy()

    candidates = [s for s in setups if getattr(s, "valid", False)]
    if use_bias_filter:
        candidates = [s for s in candidates if s.bias_pass]
    candidates = sorted(candidates, key=lambda s: s.entry_time)

    rows = []
    equity = initial_equity
    last_exit_time = None

    for s in candidates:
        if last_exit_time is not None and s.entry_time <= last_exit_time:
            continue  # overlapping with an already-open trade, skip

        start_pos = idx.searchsorted(s.entry_time) + 1
        exit_time, exit_price, outcome = None, None, None

        for k in range(start_pos, len(idx)):
            hi, lo = highs[k], lows[k]
            if s.side == "long":
                stop_hit = lo <= s.stop
                target_hit = hi >= s.target
            else:
                stop_hit = hi >= s.stop
                target_hit = lo <= s.target

            if stop_hit and target_hit:
                exit_time, exit_price, outcome = idx[k], s.stop, "loss"
                break
            elif stop_hit:
                exit_time, exit_price, outcome = idx[k], s.stop, "loss"
                break
            elif target_hit:
                exit_time, exit_price, outcome = idx[k], s.target, "win"
                break

        if exit_time is None:
            exit_time, exit_price, outcome = idx[-1], closes[-1], "open_at_end"

        r_multiple = ((exit_price - s.entry_price) / s.risk if s.side == "long"
                      else (s.entry_price - exit_price) / s.risk)
        planned_reward_R = abs(s.target - s.entry_price) / s.risk

        dollar_risk = equity * (risk_pct / 100.0)
        pnl = r_multiple * dollar_risk
        equity += pnl

        rows.append({
            "entry_time": s.entry_time, "exit_time": exit_time, "side": s.side,
            "entry_price": s.entry_price, "exit_price": exit_price,
            "stop": s.stop, "target": s.target, "r_multiple": r_multiple,
            "planned_reward_R": planned_reward_R,
            "outcome": outcome, "pnl": pnl, "equity_after": equity,
            "bias_pass": s.bias_pass,
        })
        last_exit_time = exit_time

    return pd.DataFrame(rows)


def equity_curve_daily(trade_log: pd.DataFrame, initial_equity, start, end):
    """Forward-filled daily equity series for Sharpe/drawdown/plotting."""
    dates = pd.date_range(start, end, freq="D", tz="UTC")
    if trade_log.empty:
        return pd.Series(initial_equity, index=dates)
    closes = trade_log.set_index("exit_time")["equity_after"].sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]
    series = closes.reindex(dates.union(closes.index)).ffill().fillna(initial_equity)
    series = series.reindex(dates).ffill().fillna(initial_equity)
    return series


def compute_stats(trade_log: pd.DataFrame, initial_equity, start, end):
    if trade_log.empty:
        return {
            "total_trades": 0, "win_rate": np.nan, "avg_win_r": np.nan,
            "avg_loss_r": np.nan, "avg_r": np.nan, "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0, "sharpe_ratio": np.nan,
        }

    wins = trade_log[trade_log["outcome"] == "win"]
    losses = trade_log[trade_log["outcome"] == "loss"]
    n = len(trade_log)
    win_rate = len(wins) / n if n else np.nan
    avg_win_r = wins["r_multiple"].mean() if len(wins) else np.nan
    avg_loss_r = losses["r_multiple"].mean() if len(losses) else np.nan
    avg_r = trade_log["r_multiple"].mean()

    eq = equity_curve_daily(trade_log, initial_equity, start, end)
    total_return_pct = (eq.iloc[-1] / initial_equity - 1) * 100
    running_max = eq.cummax()
    drawdown = (eq - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100

    daily_ret = eq.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(365)) if daily_ret.std() > 0 else np.nan

    return {
        "total_trades": n, "win_rate": win_rate, "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r, "avg_r": avg_r, "total_return_pct": total_return_pct,
        "max_drawdown_pct": max_drawdown_pct, "sharpe_ratio": sharpe,
    }
