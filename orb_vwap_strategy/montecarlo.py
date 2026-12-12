"""
Monte Carlo significance testing for a chosen backtest's trade log.

Two different questions, two different simulations:

1. BOOTSTRAP RESAMPLING ("how much does luck in trade *order/selection* alone
   explain the result?"): resample the actual observed R-multiples WITH
   REPLACEMENT, same count as the real trade log, 1000+ times. Each draw is
   replayed through the same compounding position-sizing rule (risk 1.5% of
   equity-at-that-point per trade) to get a final return. This produces a
   distribution of plausible outcomes consistent with the empirical R-multiple
   distribution we actually observed, and answers: "given the trades we saw,
   how likely is it that the result was in fact <= 0%, or <= buy-and-hold,
   just from which specific trades happened to land in this window?"

2. FAIR-GAME NULL ("is there evidence of directional edge at all?"): simulate
   the SAME NUMBER of trades with a coin-flip (p=0.5) win/loss outcome, using
   the strategy's OWN average win-R and average loss-R magnitudes (i.e. the
   same risk:reward structure the target/stop combination produces), 1000+
   times. This is the distribution of outcomes a trader would see with zero
   directional skill but the identical R:R payoff structure. p-value = the
   fraction of null draws whose final return is >= the strategy's actual
   observed return (one-sided test of "beats a coin flip with this R:R").

Both use compounding (risk_pct of CURRENT equity per trade), matching the
real engine, so the simulated distributions are on the same total-return
scale as the actual backtest.
"""
import numpy as np


def _simulate_path(r_multiples, initial_equity, risk_pct):
    equity = initial_equity
    for r in r_multiples:
        equity += r * (equity * risk_pct)
    return equity


def bootstrap_resample(r_multiples, initial_equity, risk_pct, n_draws=2000, seed=42):
    rng = np.random.default_rng(seed)
    r_multiples = np.asarray(r_multiples)
    n = len(r_multiples)
    finals = np.empty(n_draws)
    for i in range(n_draws):
        draw = rng.choice(r_multiples, size=n, replace=True)
        finals[i] = _simulate_path(draw, initial_equity, risk_pct)
    returns_pct = (finals / initial_equity - 1) * 100
    return returns_pct


def fair_game_null(n_trades, avg_win_r, avg_loss_r, initial_equity, risk_pct,
                    win_prob=0.5, n_draws=2000, seed=43):
    """Coin-flip null preserving the strategy's own average win/loss R
    magnitudes (its risk:reward structure) but with NO directional skill."""
    rng = np.random.default_rng(seed)
    finals = np.empty(n_draws)
    for i in range(n_draws):
        wins = rng.random(n_trades) < win_prob
        r_multiples = np.where(wins, avg_win_r, avg_loss_r)
        finals[i] = _simulate_path(r_multiples, initial_equity, risk_pct)
    returns_pct = (finals / initial_equity - 1) * 100
    return returns_pct


def significance_report(trades, initial_equity, risk_pct, observed_total_return_pct,
                         buy_and_hold_return_pct, n_draws=2000):
    r_multiples = np.array([t["r_multiple"] for t in trades])
    n_trades = len(r_multiples)
    wins = r_multiples[r_multiples > 0]
    losses = r_multiples[r_multiples <= 0]
    avg_win_r = wins.mean() if len(wins) else 0.0
    avg_loss_r = losses.mean() if len(losses) else 0.0

    boot_returns = bootstrap_resample(r_multiples, initial_equity, risk_pct, n_draws=n_draws)
    null_returns = fair_game_null(n_trades, avg_win_r, avg_loss_r, initial_equity, risk_pct,
                                   n_draws=n_draws)

    p_boot_le_zero = float(np.mean(boot_returns <= 0))
    p_boot_le_bh = float(np.mean(boot_returns <= buy_and_hold_return_pct))
    p_null_ge_observed = float(np.mean(null_returns >= observed_total_return_pct))

    return dict(
        n_trades=n_trades,
        n_draws=n_draws,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        boot_mean_return_pct=float(boot_returns.mean()),
        boot_ci_5_95=(float(np.percentile(boot_returns, 5)), float(np.percentile(boot_returns, 95))),
        p_bootstrap_return_le_zero=p_boot_le_zero,
        p_bootstrap_underperforms_buy_and_hold=p_boot_le_bh,
        null_mean_return_pct=float(null_returns.mean()),
        null_ci_5_95=(float(np.percentile(null_returns, 5)), float(np.percentile(null_returns, 95))),
        p_value_vs_random_fair_game=p_null_ge_observed,
        observed_total_return_pct=observed_total_return_pct,
        buy_and_hold_return_pct=buy_and_hold_return_pct,
    ), boot_returns, null_returns
