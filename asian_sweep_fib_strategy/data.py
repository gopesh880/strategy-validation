"""
Pulls BTC/USDT OHLCV history from Binance via ccxt and caches it locally as CSV.

We fetch 15-minute candles as the single source of truth (finest resolution
requested) and resample upward (1h, 4h) everywhere else in the pipeline, so
sweep/reclaim/entry mechanics and the higher-timeframe EMA filter are all
derived from the same underlying prints -- no risk of the 1h and 15m series
disagreeing with each other.
"""
import os
import time
from datetime import datetime, timezone

import ccxt
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def fetch_ohlcv_range(symbol="BTC/USDT", timeframe="15m", years=2.1, exchange_id="binance"):
    """Paginate through ccxt fetch_ohlcv until we cover `years` of history up to now.

    Returns a DataFrame indexed by UTC timestamp with columns open/high/low/close/volume.
    Caches to CSV so re-runs don't re-hit the exchange.
    """
    cache_path = os.path.join(CACHE_DIR, f"{symbol.replace('/', '')}_{timeframe}.csv")
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, parse_dates=["timestamp"], index_col="timestamp")
        # refresh if cache is stale (older than 1 day) by re-running fetch to append newest bars
        if (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds() < 2 * 3600:
            return df
        since_ms = int(df.index[-1].timestamp() * 1000) + 1
        new_df = _fetch_from(exchange_id, symbol, timeframe, since_ms)
        if len(new_df):
            df = pd.concat([df, new_df])
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df.to_csv(cache_path)
        return df

    end = datetime.now(timezone.utc)
    start = end - pd.Timedelta(days=int(years * 365.25))
    since_ms = int(start.timestamp() * 1000)
    df = _fetch_from(exchange_id, symbol, timeframe, since_ms)
    df.to_csv(cache_path)
    return df


def _fetch_from(exchange_id, symbol, timeframe, since_ms):
    exchange_class = getattr(ccxt, exchange_id)
    ex = exchange_class({"enableRateLimit": True})
    limit = 1000
    all_rows = []
    now_ms = ex.milliseconds()
    cursor = since_ms
    while cursor < now_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=limit)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        if last_ts <= cursor:
            break
        cursor = last_ts + 1
        if len(batch) < limit:
            break
        time.sleep(ex.rateLimit / 1000.0)

    if not all_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"]).set_index(
            pd.DatetimeIndex([], name="timestamp")
        )

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="timestamp").set_index("timestamp").sort_index()
    return df


def resample(df, rule):
    """Resample OHLCV to a coarser timeframe, e.g. '1h', '4h'."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.resample(rule).agg(agg)
    return out.dropna(subset=["open", "high", "low", "close"])


if __name__ == "__main__":
    df15 = fetch_ohlcv_range()
    print(f"15m candles: {len(df15)}  range: {df15.index[0]} -> {df15.index[-1]}")
    df1h = resample(df15, "1h")
    df4h = resample(df15, "4h")
    print(f"1h candles: {len(df1h)}")
    print(f"4h candles: {len(df4h)}")
