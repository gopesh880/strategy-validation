"""
Session ranges, sweep detection, HTF bias filter, and Fibonacci entry logic.

All session boundaries below are UTC. IST (UTC+5:30) equivalents noted in
comments so they can be sanity-checked against a chart that's set to IST.

    Asian session:  00:00-08:00 UTC  ==  05:30-13:30 IST
    London session: 08:00-16:00 UTC  ==  13:30-21:30 IST
    New York:       13:00-21:00 UTC  ==  18:30-02:30 IST (next day)

We scan for sweeps across 08:00-21:00 UTC, i.e. the full London+NY window
(they overlap 13:00-16:00 UTC by design -- that's real market structure,
not a bug).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

ASIAN_START_H, ASIAN_END_H = 0, 8
SESSION_SCAN_END_H = 21  # London+NY window ends 21:00 UTC


def compute_asian_ranges(df15: pd.DataFrame) -> pd.DataFrame:
    """One row per UTC calendar day with the Asian session's high/low."""
    idx = df15.index
    day = idx.normalize()
    hour = idx.hour
    asian_mask = (hour >= ASIAN_START_H) & (hour < ASIAN_END_H)
    asian = df15[asian_mask].copy()
    asian["day"] = day[asian_mask]
    ranges = asian.groupby("day").agg(asian_high=("high", "max"), asian_low=("low", "min"))
    ranges["session_scan_start"] = ranges.index + pd.Timedelta(hours=ASIAN_END_H)
    ranges["session_scan_end"] = ranges.index + pd.Timedelta(hours=SESSION_SCAN_END_H)
    return ranges


@dataclass
class SweepEvent:
    side: str  # 'long' (low swept) or 'short' (high swept)
    day: pd.Timestamp
    breach_time: pd.Timestamp
    reclaim_time: Optional[pd.Timestamp]
    sweep_extreme: float  # lowest low (long) / highest high (short) reached
    asian_high: float
    asian_low: float
    reclaimed: bool


def detect_sweeps(df15: pd.DataFrame, asian_ranges: pd.DataFrame, threshold_pct: float, reclaim_n: int):
    """Strict numeric sweep rule, scanned candle-by-candle per day per side.

    threshold_pct: e.g. 0.1 means price must breach the Asian extreme by >= 0.1%.
    reclaim_n: breach candle + next (reclaim_n - 1) candles must include a close
               back on the correct side of the Asian extreme, else logged as failed.

    Only one pending breach per side is tracked at a time (no duplicate signals
    from the same excursion); after a breach resolves (reclaimed or timed out),
    scanning resumes from the candle right after the resolution window.
    """
    events = []
    highs = df15["high"].to_numpy()
    lows = df15["low"].to_numpy()
    closes = df15["close"].to_numpy()
    times = df15.index

    for day, row in asian_ranges.iterrows():
        a_high, a_low = row["asian_high"], row["asian_low"]
        if pd.isna(a_high) or pd.isna(a_low):
            continue
        window = df15.loc[row["session_scan_start"] : row["session_scan_end"]]
        if window.empty:
            continue
        w_highs = window["high"].to_numpy()
        w_lows = window["low"].to_numpy()
        w_closes = window["close"].to_numpy()
        w_times = window.index
        n = len(window)

        low_thresh = a_low * (1 - threshold_pct / 100.0)
        high_thresh = a_high * (1 + threshold_pct / 100.0)

        i = 0
        while i < n:
            # --- long side: breach below asian_low by >= threshold_pct ---
            if w_lows[i] < low_thresh:
                end = min(i + reclaim_n, n)
                seg_low = w_lows[i:end].min()
                reclaim_idx = None
                for j in range(i, end):
                    if w_closes[j] > a_low:
                        reclaim_idx = j
                        break
                if reclaim_idx is not None:
                    events.append(
                        SweepEvent(
                            side="long",
                            day=day,
                            breach_time=w_times[i],
                            reclaim_time=w_times[reclaim_idx],
                            sweep_extreme=seg_low,
                            asian_high=a_high,
                            asian_low=a_low,
                            reclaimed=True,
                        )
                    )
                    i = reclaim_idx + 1
                    continue
                else:
                    events.append(
                        SweepEvent(
                            side="long",
                            day=day,
                            breach_time=w_times[i],
                            reclaim_time=None,
                            sweep_extreme=seg_low,
                            asian_high=a_high,
                            asian_low=a_low,
                            reclaimed=False,
                        )
                    )
                    i = end
                    continue

            # --- short side: breach above asian_high by >= threshold_pct ---
            if w_highs[i] > high_thresh:
                end = min(i + reclaim_n, n)
                seg_high = w_highs[i:end].max()
                reclaim_idx = None
                for j in range(i, end):
                    if w_closes[j] < a_high:
                        reclaim_idx = j
                        break
                if reclaim_idx is not None:
                    events.append(
                        SweepEvent(
                            side="short",
                            day=day,
                            breach_time=w_times[i],
                            reclaim_time=w_times[reclaim_idx],
                            sweep_extreme=seg_high,
                            asian_high=a_high,
                            asian_low=a_low,
                            reclaimed=True,
                        )
                    )
                    i = reclaim_idx + 1
                    continue
                else:
                    events.append(
                        SweepEvent(
                            side="short",
                            day=day,
                            breach_time=w_times[i],
                            reclaim_time=None,
                            sweep_extreme=seg_high,
                            asian_high=a_high,
                            asian_low=a_low,
                            reclaimed=False,
                        )
                    )
                    i = end
                    continue
            i += 1

    return events


def compute_4h_ema200(df4h: pd.DataFrame) -> pd.Series:
    return df4h["close"].ewm(span=200, adjust=False).mean()


def bias_at(ema4h: pd.Series, t: pd.Timestamp) -> Optional[float]:
    """Last known 4h EMA200 value as-of time t (no lookahead: uses the most
    recently *closed* 4h bar strictly before t)."""
    pos = ema4h.index.searchsorted(t, side="left") - 1
    if pos < 0:
        return None
    return ema4h.iloc[pos]


@dataclass
class Setup:
    side: str
    day: pd.Timestamp
    breach_time: pd.Timestamp
    reclaim_time: pd.Timestamp
    sweep_extreme: float
    asian_high: float
    asian_low: float
    swing_time: Optional[pd.Timestamp] = None
    swing_price: Optional[float] = None
    entry_time: Optional[pd.Timestamp] = None
    entry_price: Optional[float] = None
    bias_ema4h: Optional[float] = None
    bias_pass: Optional[bool] = None
    status: str = "pending"  # 'filled' | 'missed_no_swing' | 'missed_no_retrace'


def build_setups(df15: pd.DataFrame, sweeps, ema4h: pd.Series, swing_k: int, entry_m: int):
    """Turn confirmed (reclaimed) sweeps into Fibonacci entry setups.

    Swing point: simple local-extreme rule -- the max high (long) / min low
    (short) over the K candles immediately following the reclaim candle.
    Fib zone: 61.8%-78.6% retracement measured from sweep_extreme (0%) to
    swing_price (100%). Entry is a limit order at the zone midpoint (70.2%),
    filled the first time price trades through it within M candles of the
    swing forming. bias_pass is tagged but NOT applied here -- filtering
    happens in the backtest layer so filtered/unfiltered can be compared
    from the same setup list.
    """
    setups = []
    idx = df15.index
    highs = df15["high"].to_numpy()
    lows = df15["low"].to_numpy()

    for ev in sweeps:
        if not ev.reclaimed:
            continue
        s = Setup(
            side=ev.side,
            day=ev.day,
            breach_time=ev.breach_time,
            reclaim_time=ev.reclaim_time,
            sweep_extreme=ev.sweep_extreme,
            asian_high=ev.asian_high,
            asian_low=ev.asian_low,
        )

        reclaim_pos = idx.searchsorted(ev.reclaim_time)
        swing_start = reclaim_pos + 1
        swing_end = min(swing_start + swing_k, len(idx))
        if swing_start >= swing_end:
            s.status = "missed_no_swing"
            setups.append(s)
            continue

        if ev.side == "long":
            seg = highs[swing_start:swing_end]
            rel_i = int(np.argmax(seg))
            s.swing_price = float(seg[rel_i])
        else:
            seg = lows[swing_start:swing_end]
            rel_i = int(np.argmin(seg))
            s.swing_price = float(seg[rel_i])
        swing_pos = swing_start + rel_i
        s.swing_time = idx[swing_pos]

        fib_618 = s.swing_price - 0.618 * (s.swing_price - s.sweep_extreme) if ev.side == "long" \
            else s.swing_price + 0.618 * (s.sweep_extreme - s.swing_price)
        fib_786 = s.swing_price - 0.786 * (s.swing_price - s.sweep_extreme) if ev.side == "long" \
            else s.swing_price + 0.786 * (s.sweep_extreme - s.swing_price)
        entry_limit = (fib_618 + fib_786) / 2.0

        entry_start = swing_pos + 1
        entry_end = min(entry_start + entry_m, len(idx))
        filled = False
        for k in range(entry_start, entry_end):
            if ev.side == "long" and lows[k] <= entry_limit:
                s.entry_time, s.entry_price, s.status = idx[k], entry_limit, "filled"
                filled = True
                break
            if ev.side == "short" and highs[k] >= entry_limit:
                s.entry_time, s.entry_price, s.status = idx[k], entry_limit, "filled"
                filled = True
                break
        if not filled:
            s.status = "missed_no_retrace"

        if s.entry_time is not None:
            b = bias_at(ema4h, s.entry_time)
            s.bias_ema4h = b
            if b is not None:
                price_ref = s.entry_price
                s.bias_pass = (price_ref > b) if ev.side == "long" else (price_ref < b)

        setups.append(s)

    return setups
