"""
ORB + VWAP intraday backtest engine.

PLAIN-LANGUAGE LOGIC (read this before the code below)
--------------------------------------------------------------------------
Each trading day is treated independently (no overnight positions):

1. OPENING RANGE: the very first 15-min candle of the day (09:15-09:30 IST)
   defines OR_high and OR_low. Nothing before/after this single candle counts.

2. VWAP: from 09:15 onward, cumulative (typical_price x volume) / cumulative
   volume, reset every day. Typical price = (High+Low+Close)/3 per candle.
   -> Exception: NIFTY50 (^NSEI) has zero reported volume in this data source
   (see data_utils.py docstring). When cumulative volume is 0, VWAP is
   undefined, so we fall back to a plain running average of typical price
   (a TWAP). This is flagged wherever it happens.

3. FROM THE SECOND CANDLE ONWARD (09:30 candle to the 15:00 candle -- the
   15:15 candle is reserved purely for the mandatory square-off and is never
   scanned for new entries), on each candle close we check:
     LONG trigger:  close > OR_high * (1 + X)   AND   close > VWAP(at this candle)
     SHORT trigger: close < OR_low  * (1 - X)   AND   close < VWAP(at this candle)
   where X is the breakout threshold (0%, 0.05%, 0.10%).
   Optional volume filter: candle volume >= Y * mean(volume of the preceding
   Z candles, within the same day only). Tested at Y in {1.2, 1.5, 2.0} x
   Z in {5, 10, 20}, plus a "no filter" baseline.

4. ONE TRADE PER DAY *PER DIRECTION*: the first valid long signal of the day
   is the only long trade attempted that day; the first valid short signal is
   the only short trade attempted that day. A long and a short CAN both occur
   on the same day (sequentially -- e.g. long stopped out, then price reverses
   into a genuine short breakout later), because the "one trade" rule is
   scoped per direction, not per day, per the spec. Every extra valid signal
   that is skipped because its direction was already used is logged as a
   "second breakout" event so we can report how often the constraint bites.

5. RISK / EXIT: stop-loss is the opposite side of the opening range (OR_low
   for longs, OR_high for shorts) with a small fixed buffer (0.05% of price,
   held constant across the sweep -- only X, the volume filter, and the
   target type are swept, to keep the grid from exploding combinatorially).
   Target is one of: 1.5R, 2R, or "previous day's high/low" (falls back to 2R
   -- logged -- if there's no prior day in the dataset, or if the prev-day
   level sits on the wrong side of the entry price and so can't serve as a
   target). Position size risks a fixed 1.5% of current (compounding) equity
   per trade: PnL = R_multiple x (equity_at_entry x 1.5%).
   Bar-by-bar from the candle AFTER entry: if a candle's high/low touches the
   target or the stop, the trade exits there (if both are touched in the same
   candle we conservatively assume the stop was hit first). If neither is hit
   by the 15:15 candle, the trade is force-closed at that candle's OPEN price,
   standing in for a 15:15 IST square-off (matching MIS auto square-off).

ASSUMPTIONS FLAGGED EXPLICITLY (also repeated in the final report):
 - Entry fill = the signal candle's close (no slippage/latency modeled here;
   overall cost impact is estimated separately in the report).
 - Stop/target fill = the exact stop/target price when touched intrabar (i.e.
   no gap-through slippage).
 - Simultaneous stop+target touch in one candle -> stop assumed to win (the
   conservative assumption).
"""
import numpy as np
import pandas as pd

SESSION_TIMES = pd.date_range("09:15", "15:15", freq="15min").strftime("%H:%M").tolist()  # 25 bars
FIRST_ENTRY_TIME = "09:30"   # earliest bar that can generate a signal
LAST_ENTRY_TIME = "15:00"    # latest bar that can generate a signal
FORCE_EXIT_TIME = "15:15"    # bar whose OPEN stands in for the 15:15 square-off price

DEFAULT_SL_BUFFER_PCT = 0.0005   # 0.05% fixed buffer beyond OR high/low, not swept
DEFAULT_RISK_PCT = 0.015         # 1.5% of equity risked per trade
DEFAULT_INITIAL_EQUITY = 100_000.0


def _daily_groups(df):
    """Yield (date, day_df) for each complete trading session (25 bars)."""
    df = df.copy()
    df["date"] = df.index.normalize()
    df["time"] = df.index.strftime("%H:%M")
    for date, day_df in df.groupby("date"):
        # keep only a session that has ALL 25 expected bars -- drops the
        # currently-in-progress live trading day, and any day with data gaps.
        if set(day_df["time"]) >= set(SESSION_TIMES) and len(day_df) >= len(SESSION_TIMES):
            day_df = day_df[day_df["time"].isin(SESSION_TIMES)].sort_index()
            yield date, day_df


def _session_vwap(day_df):
    """Cumulative VWAP within one session; falls back to TWAP if volume is
    all-zero (as it always is for ^NSEI in this data source)."""
    typical = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3.0
    cum_vol = day_df["Volume"].cumsum()
    if cum_vol.iloc[-1] == 0:
        # TWAP fallback: equal-weighted running mean of typical price.
        vwap = typical.expanding().mean()
        is_twap_fallback = True
    else:
        vwap = (typical * day_df["Volume"]).cumsum() / cum_vol.replace(0, np.nan)
        vwap = vwap.ffill()
        is_twap_fallback = False
    return vwap, is_twap_fallback


def run_backtest(df, threshold_pct, vol_filter, target_type,
                  sl_buffer_pct=DEFAULT_SL_BUFFER_PCT,
                  risk_pct=DEFAULT_RISK_PCT,
                  initial_equity=DEFAULT_INITIAL_EQUITY):
    """
    df: session-filtered 15m OHLCV DataFrame (IST index), single instrument.
    threshold_pct: e.g. 0.0005 for 0.05%.
    vol_filter: None, or (Y, Z) tuple e.g. (1.5, 10).
    target_type: '1.5R', '2R', or 'prevday'.
    Returns: trades (list of dict), daily_equity (DataFrame), extra_stats (dict)
    """
    trades = []
    equity = initial_equity
    daily_equity_records = []
    second_breakout_count = 0     # signals skipped because that direction was already used today
    prevday_fallback_count = 0    # 'prevday' target requests that fell back to 2R
    twap_fallback_used = False

    prev_day_high, prev_day_low = None, None

    for date, day_df in _daily_groups(df):
        idx_name = day_df.index.name or "index"
        day_df = day_df.reset_index().rename(columns={idx_name: "dt"})

        vwap, is_twap = _session_vwap(day_df.set_index("dt"))
        vwap = vwap.values
        if is_twap:
            twap_fallback_used = True

        or_high = day_df.loc[0, "High"]
        or_low = day_df.loc[0, "Low"]

        long_taken, short_taken = False, False
        open_trade = None  # dict while a position is live
        day_trades = []

        n = len(day_df)
        for i in range(1, n):
            t = day_df.loc[i, "time"]
            row = day_df.loc[i]

            # ---- manage an open position first ----
            if open_trade is not None:
                direction = open_trade["direction"]
                sl, tgt = open_trade["sl"], open_trade["target"]
                hit_sl = (row["Low"] <= sl) if direction == "LONG" else (row["High"] >= sl)
                hit_tgt = (row["High"] >= tgt) if direction == "LONG" else (row["Low"] <= tgt)
                exit_price, exit_reason = None, None
                if t == FORCE_EXIT_TIME:
                    exit_price, exit_reason = row["Open"], "TIME_EXIT"
                elif hit_sl:
                    exit_price, exit_reason = sl, "SL"
                elif hit_tgt:
                    exit_price, exit_reason = tgt, "TARGET"

                if exit_price is not None:
                    entry_price = open_trade["entry_price"]
                    risk_per_share = open_trade["risk_per_share"]
                    if direction == "LONG":
                        r_mult = (exit_price - entry_price) / risk_per_share
                    else:
                        r_mult = (entry_price - exit_price) / risk_per_share
                    pnl = r_mult * open_trade["risk_amount"]
                    equity += pnl
                    day_trades.append({
                        **open_trade,
                        "exit_time": row["dt"], "exit_price": exit_price,
                        "exit_reason": exit_reason, "r_multiple": r_mult,
                        "pnl": pnl, "equity_after": equity,
                    })
                    open_trade = None
                    if direction == "LONG":
                        long_taken = True
                    else:
                        short_taken = True

            # entries only allowed in the entry window, and only if flat
            if open_trade is None and FIRST_ENTRY_TIME <= t <= LAST_ENTRY_TIME:
                close = row["Close"]
                vw = vwap[i]

                long_ok = close > or_high * (1 + threshold_pct) and close > vw
                short_ok = close < or_low * (1 - threshold_pct) and close < vw

                if vol_filter is not None:
                    Y, Z = vol_filter
                    prev_vols = day_df.loc[max(0, i - Z):i - 1, "Volume"]
                    avg_vol = prev_vols.mean() if len(prev_vols) > 0 else np.nan
                    vol_ok = (not np.isnan(avg_vol)) and avg_vol > 0 and row["Volume"] >= Y * avg_vol
                    long_ok = long_ok and vol_ok
                    short_ok = short_ok and vol_ok

                if long_ok and not long_taken:
                    entry_price = close
                    sl = or_low * (1 - sl_buffer_pct)
                    risk_per_share = entry_price - sl
                    if risk_per_share <= 0:
                        long_taken = True  # degenerate, skip
                    else:
                        target, fallback = _compute_target(target_type, entry_price, risk_per_share,
                                                              "LONG", prev_day_high, prev_day_low)
                        if fallback:
                            prevday_fallback_count += 1
                        risk_amount = equity * risk_pct
                        open_trade = dict(direction="LONG", entry_time=row["dt"], entry_price=entry_price,
                                           sl=sl, target=target, risk_per_share=risk_per_share,
                                           risk_amount=risk_amount, date=date)
                elif long_ok and long_taken:
                    second_breakout_count += 1

                if short_ok and open_trade is None and not short_taken:
                    entry_price = close
                    sl = or_high * (1 + sl_buffer_pct)
                    risk_per_share = sl - entry_price
                    if risk_per_share <= 0:
                        short_taken = True
                    else:
                        target, fallback = _compute_target(target_type, entry_price, risk_per_share,
                                                              "SHORT", prev_day_high, prev_day_low)
                        if fallback:
                            prevday_fallback_count += 1
                        risk_amount = equity * risk_pct
                        open_trade = dict(direction="SHORT", entry_time=row["dt"], entry_price=entry_price,
                                           sl=sl, target=target, risk_per_share=risk_per_share,
                                           risk_amount=risk_amount, date=date)
                elif short_ok and short_taken:
                    second_breakout_count += 1

        # safety: force-close anything still open at day end (shouldn't normally trigger
        # since FORCE_EXIT_TIME handles it, but guards against edge cases)
        if open_trade is not None:
            last_row = day_df.iloc[-1]
            entry_price = open_trade["entry_price"]
            exit_price = last_row["Close"]
            risk_per_share = open_trade["risk_per_share"]
            if open_trade["direction"] == "LONG":
                r_mult = (exit_price - entry_price) / risk_per_share
            else:
                r_mult = (entry_price - exit_price) / risk_per_share
            pnl = r_mult * open_trade["risk_amount"]
            equity += pnl
            day_trades.append({**open_trade, "exit_time": last_row["dt"], "exit_price": exit_price,
                                "exit_reason": "TIME_EXIT_FALLBACK", "r_multiple": r_mult,
                                "pnl": pnl, "equity_after": equity})

        trades.extend(day_trades)
        daily_equity_records.append({"date": date, "equity": equity,
                                      "n_trades": len(day_trades)})

        prev_day_high = day_df["High"].max()
        prev_day_low = day_df["Low"].min()

    daily_equity = pd.DataFrame(daily_equity_records).set_index("date")
    extra_stats = dict(second_breakout_count=second_breakout_count,
                        prevday_fallback_count=prevday_fallback_count,
                        twap_fallback_used=twap_fallback_used,
                        n_trading_days=len(daily_equity))
    return trades, daily_equity, extra_stats


def _compute_target(target_type, entry_price, risk_per_share, direction, prev_day_high, prev_day_low):
    """Returns (target_price, used_fallback_bool)."""
    if target_type == "1.5R":
        mult = 1.5
    elif target_type == "2R":
        mult = 2.0
    elif target_type == "prevday":
        if direction == "LONG":
            if prev_day_high is not None and prev_day_high > entry_price:
                return prev_day_high, False
        else:
            if prev_day_low is not None and prev_day_low < entry_price:
                return prev_day_low, False
        mult = 2.0  # fallback when no usable prior-day level
        return (entry_price + mult * risk_per_share if direction == "LONG"
                else entry_price - mult * risk_per_share), True
    else:
        raise ValueError(target_type)
    return (entry_price + mult * risk_per_share if direction == "LONG"
            else entry_price - mult * risk_per_share), False
