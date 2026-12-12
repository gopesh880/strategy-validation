"""
Statistical significance testing for the strategy's trade log.

Three complementary tests, each answering a different question:

  A) Bootstrap resample of the REALIZED R-multiples (>=1000 draws-with-
     replacement of the actual trade outcomes). Answers: "given the exact
     sample of trades I got, how much does luck/sequencing in the sample
     itself vary my results, and is the mean R distinguishable from zero?"

  B) "Fair-game" null Monte Carlo (>=1000 runs). For every trade we know its
     planned reward in R (2, 3, or the variable Asian-range distance) and its
     risk (always 1R by construction). If price had NO edge and behaved like
     a fair coin-flip / symmetric random walk between the stop and target
     barriers, the classic gambler's-ruin result gives the win probability
     for that trade as risk/(risk+reward) = 1/(1+reward_R). We simulate the
     SAME sequence of trades (same planned R:R per trade, same position
     sizing) but with outcomes drawn from that fair-game probability instead
     of what actually happened. This directly answers "is my edge
     distinguishable from random/no-edge trading with the same risk:reward
     structure?" -- which is what a p-value "vs random" should mean here.

  C) Buy-and-hold comparison over the identical date range, plus where the
     strategy's actual/bootstrapped return falls relative to it.

One important, slightly counterintuitive fact we surface explicitly: pure
order-shuffling of a fixed set of compounding percentage returns does NOT
change the final compounded return (multiplication is commutative) -- it
only changes the equity path and therefore max drawdown. We still run it
because the user explicitly asked for order-randomization, and because the
drawdown distribution it produces is genuinely useful (tells you how much
worse your drawdown could have been with the exact same trades in a
different sequence).
"""
import numpy as np
import pandas as pd

RNG_SEED = 42


def order_shuffle_drawdown(trade_log: pd.DataFrame, initial_equity, risk_pct, n_sims=2000):
    """Shuffle trade ORDER (not outcomes) to get a distribution of max
    drawdown paths achievable with the exact same set of trades."""
    rng = np.random.default_rng(RNG_SEED)
    r = trade_log["r_multiple"].to_numpy()
    step = r * (risk_pct / 100.0)
    n = len(step)
    final_returns = np.empty(n_sims)
    max_dds = np.empty(n_sims)

    for i in range(n_sims):
        perm = rng.permutation(step)
        equity = initial_equity * np.cumprod(1 + perm)
        final_returns[i] = equity[-1] / initial_equity - 1
        running_max = np.maximum.accumulate(equity)
        dd = (equity - running_max) / running_max
        max_dds[i] = dd.min()

    return {
        "final_returns": final_returns,   # should be ~constant -- see docstring
        "max_drawdowns": max_dds,
        "return_is_order_invariant": np.allclose(final_returns, final_returns[0], rtol=1e-9),
    }


def bootstrap_resample(trade_log: pd.DataFrame, initial_equity, risk_pct, n_sims=5000):
    """Draw-with-replacement resampling of the realized R-multiples."""
    rng = np.random.default_rng(RNG_SEED)
    r = trade_log["r_multiple"].to_numpy()
    n = len(r)
    total_returns = np.empty(n_sims)
    mean_rs = np.empty(n_sims)

    for i in range(n_sims):
        sample = rng.choice(r, size=n, replace=True)
        equity = initial_equity * np.prod(1 + sample * (risk_pct / 100.0))
        total_returns[i] = equity / initial_equity - 1
        mean_rs[i] = sample.mean()

    observed_mean_r = r.mean()
    p_mean_r_le_zero = float((mean_rs <= 0).mean())

    return {
        "total_returns": total_returns,
        "mean_rs": mean_rs,
        "observed_mean_r": observed_mean_r,
        "p_value_no_edge": p_mean_r_le_zero,  # P(bootstrapped mean R <= 0)
    }


def fair_game_null(trade_log: pd.DataFrame, initial_equity, risk_pct, n_sims=5000):
    """Same sequence of planned R:R per trade, outcomes redrawn from the
    win probability a fair (no-edge) symmetric random walk would imply for
    that trade's risk:reward ratio (gambler's ruin: p_win = 1/(1+reward_R))."""
    rng = np.random.default_rng(RNG_SEED)
    reward_R = trade_log["planned_reward_R"].to_numpy()
    p_win = 1.0 / (1.0 + reward_R)
    n = len(reward_R)

    total_returns = np.empty(n_sims)
    mean_rs = np.empty(n_sims)

    for i in range(n_sims):
        wins = rng.random(n) < p_win
        r = np.where(wins, reward_R, -1.0)
        equity = initial_equity * np.prod(1 + r * (risk_pct / 100.0))
        total_returns[i] = equity / initial_equity - 1
        mean_rs[i] = r.mean()

    observed_total_return = (trade_log["equity_after"].iloc[-1] / initial_equity - 1)
    observed_mean_r = trade_log["r_multiple"].mean()

    p_value_return = float((total_returns >= observed_total_return).mean())
    p_value_mean_r = float((mean_rs >= observed_mean_r).mean())

    return {
        "total_returns": total_returns,
        "mean_rs": mean_rs,
        "observed_total_return": observed_total_return,
        "observed_mean_r": observed_mean_r,
        "p_value_return_vs_fair_game": p_value_return,
        "p_value_mean_r_vs_fair_game": p_value_mean_r,
    }


def buy_and_hold_return(df15: pd.DataFrame, start=None, end=None):
    seg = df15.loc[start:end] if (start or end) else df15
    return seg["close"].iloc[-1] / seg["close"].iloc[0] - 1


def compare_to_buy_and_hold(bootstrap_result, bh_return: float):
    total_returns = bootstrap_result["total_returns"]
    p_beat_bh = float((total_returns > bh_return).mean())
    return {
        "buy_and_hold_return": bh_return,
        "p_bootstrap_beats_buy_and_hold": p_beat_bh,
    }
