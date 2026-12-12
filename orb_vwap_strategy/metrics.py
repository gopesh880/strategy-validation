"""Performance metrics for a single backtest run."""
import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def compute_metrics(trades, daily_equity, initial_equity, extra_stats=None):
    """trades: list of trade dicts from engine.run_backtest.
    daily_equity: DataFrame indexed by date with an 'equity' column covering
    EVERY trading day in the test window (including zero-trade days) -- this
    is what makes the Sharpe ratio below reflect the real, mostly-flat nature
    of a low-frequency intraday strategy rather than only the days it traded.
    """
    n_trades = len(trades)
    if n_trades == 0:
        return dict(n_trades=0, win_rate=np.nan, avg_r=np.nan, avg_win_r=np.nan,
                    avg_loss_r=np.nan, total_return_pct=0.0, max_drawdown_pct=0.0,
                    sharpe=np.nan, trades_per_week=0.0, final_equity=initial_equity)

    r_mults = np.array([t["r_multiple"] for t in trades])
    wins = r_mults[r_mults > 0]
    losses = r_mults[r_mults <= 0]
    win_rate = len(wins) / n_trades

    final_equity = daily_equity["equity"].iloc[-1]
    total_return_pct = (final_equity / initial_equity - 1) * 100

    # daily returns computed off the FULL daily equity series (zero-trade days
    # included as 0% return days) -> honest reflection of a mostly-in-cash strategy.
    eq_series = pd.concat([pd.Series([initial_equity]), daily_equity["equity"]])
    daily_returns = eq_series.pct_change().dropna()
    if daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)
    else:
        sharpe = np.nan

    running_peak = eq_series.cummax()
    drawdown = (eq_series - running_peak) / running_peak
    max_drawdown_pct = drawdown.min() * 100

    n_trading_days = len(daily_equity)
    trades_per_week = n_trades / (n_trading_days / 5.0) if n_trading_days > 0 else np.nan

    out = dict(
        n_trades=n_trades,
        win_rate=win_rate * 100,
        avg_r=r_mults.mean(),
        avg_win_r=wins.mean() if len(wins) else np.nan,
        avg_loss_r=losses.mean() if len(losses) else np.nan,
        total_return_pct=total_return_pct,
        max_drawdown_pct=max_drawdown_pct,
        sharpe=sharpe,
        trades_per_week=trades_per_week,
        final_equity=final_equity,
        n_trading_days=n_trading_days,
    )
    if extra_stats:
        out.update(extra_stats)
    return out


def buy_and_hold_return_pct(df):
    """Simple buy-and-hold: first session open to last session close."""
    return (df["Close"].iloc[-1] / df["Open"].iloc[0] - 1) * 100
