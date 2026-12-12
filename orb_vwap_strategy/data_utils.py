"""
Data fetching / caching for the ORB+VWAP backtest.

IMPORTANT, EMPIRICALLY VERIFIED CONSTRAINT (checked live against Yahoo Finance on
2026-07-06): 15-minute intraday history for NSE symbols via yfinance is hard-capped
at 60 CALENDAR days by Yahoo's server, regardless of what start/end or period is
requested. Requesting anything older raises:
    "15m data not available ... The requested range must be within the last 60 days."
This is not a yfinance quirk we can configure around -- it's a Yahoo-side limit on
the free endpoint. So instead of "2-3 years" of 15-min bars, we actually get ~57
trading days (~11-12 weeks). This module fetches the maximum available window and
caches it to CSV so repeated runs don't re-hit the network.

Second empirical finding: ^NSEI (the index itself) always reports Volume == 0 in
yfinance's 15m bars -- Yahoo does not carry traded-volume for the index quote (the
"volume" of an index trade would properly come from NIFTY futures/options turnover,
which is a different data source not available here). This means:
  - The volume filter in the strategy CANNOT be meaningfully tested on ^NSEI.
  - VWAP on ^NSEI degrades to a simple cumulative-average of typical price (TWAP),
    since sum(volume) == 0 makes true VWAP a 0/0 division. We fall back to TWAP for
    the index and flag every result computed this way.
  - The three stock proxies (RELIANCE.NS, HDFCBANK.NS, ICICIBANK.NS) DO have real
    volume, so the volume filter and true VWAP are only meaningfully tested there.
"""
import os
import time
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

IST = "Asia/Kolkata"
SESSION_START = "09:15"
SESSION_END = "15:30"

TICKERS = {
    "NIFTY50": "^NSEI",
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
}


def _cache_path(name):
    return os.path.join(CACHE_DIR, f"{name}_15m.csv")


def fetch_15m(name, ticker, force_refresh=False, max_retries=3):
    """Download (or load cached) 15-min OHLCV, converted to IST, filtered to
    regular NSE trading hours (09:15-15:30). Returns a clean DataFrame indexed by
    IST datetime with columns Open/High/Low/Close/Volume."""
    path = _cache_path(name)
    if os.path.exists(path) and not force_refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = df.index.tz_convert(IST) if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert(IST)
        return df

    last_err = None
    for attempt in range(max_retries):
        raw = yf.download(ticker, period="60d", interval="15m", progress=False)
        if not raw.empty:
            break
        last_err = "empty download"
        time.sleep(2)
    else:
        raise RuntimeError(f"Failed to download {ticker} after {max_retries} attempts: {last_err}")

    # yfinance returns MultiIndex columns (Price, Ticker) when given a single
    # ticker in newer versions -- flatten to plain column names.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]

    raw.index = raw.index.tz_convert(IST)
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Keep only regular trading-session bars (09:15 - 15:30 IST). The 09:15 bar
    # itself is the opening-range candle; the last tradable bar starts at 15:15
    # (covers 15:15-15:30).
    session_mask = (raw.index.strftime("%H:%M") >= SESSION_START) & (raw.index.strftime("%H:%M") <= "15:15")
    raw = raw[session_mask]

    raw.to_csv(path)
    return raw


def fetch_all(force_refresh=False):
    """Fetch/cache 15m data for the index + all stock proxies. Returns a dict
    name -> DataFrame, plus prints a short data-availability audit."""
    data = {}
    print(f"{'Symbol':<10} {'Ticker':<14} {'Trading days':<14} {'First bar':<22} {'Last bar':<22} {'Has volume?'}")
    for name, ticker in TICKERS.items():
        df = fetch_15m(name, ticker, force_refresh=force_refresh)
        n_days = df.index.normalize().nunique()
        has_vol = bool((df["Volume"] > 0).any())
        print(f"{name:<10} {ticker:<14} {n_days:<14} {str(df.index.min()):<22} {str(df.index.max()):<22} {has_vol}")
        data[name] = df
    return data


if __name__ == "__main__":
    fetch_all()
