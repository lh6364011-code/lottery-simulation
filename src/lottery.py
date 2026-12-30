"""Lottery simulation helpers: exact odds, Monte Carlo draws, betting margins."""
from math import comb

import numpy as np
import pandas as pd

# ---------- Game settings (a hypothetical 6/49 game, not any real operator's rules) ----------
N_BALLS = 49          # numbers in the pool
N_PICK = 6            # numbers a player picks
TICKET_PRICE = 1.0    # dollars per ticket
FIXED_PRIZES = {3: 20, 4: 100, 5: 2_000}   # match k numbers -> fixed prize ($)
JACKPOT_BASE = 1_000_000                   # jackpot when it resets ($)
ROLLOVER_SHARE = 0.15                      # share of sales added to the jackpot when nobody wins


# ---------- Part 1: exact probabilities ----------
def match_probability(k, n_balls=N_BALLS, n_pick=N_PICK):
    """P(exactly k of the player's numbers are drawn) = C(6,k) * C(43,6-k) / C(49,6)."""
    return comb(n_pick, k) * comb(n_balls - n_pick, n_pick - k) / comb(n_balls, n_pick)


def odds_table(jackpot=JACKPOT_BASE):
    """One row per number of matches: probability, '1 in X' odds, prize, and contribution to expected value."""
    rows = []
    for k in range(N_PICK + 1):
        p = match_probability(k)
        prize = jackpot if k == N_PICK else FIXED_PRIZES.get(k, 0)
        rows.append({"matches": k, "probability": p, "one_in": 1 / p,
                     "prize": prize, "ev_contribution": p * prize})
    return pd.DataFrame(rows)


# ---------- Part 2: Monte Carlo simulation ----------
def tier_probabilities():
    """Probabilities in the order [match 3, match 4, match 5, match 6, no prize]."""
    p = [match_probability(k) for k in (3, 4, 5, 6)]
    return np.array(p + [1 - sum(p)])


def simulate_draws(n_draws, tickets_per_draw, rollover=True, seed=42):
    """Simulate a sequence of draws and return one row per draw.

    Each ticket independently lands in one prize tier, so the winner counts in a draw
    follow a multinomial distribution: we draw the counts directly instead of
    simulating millions of individual tickets.
    """
    rng = np.random.default_rng(seed)
    winners = rng.multinomial(tickets_per_draw, tier_probabilities(), size=n_draws)
    sales = tickets_per_draw * TICKET_PRICE

    jackpot = JACKPOT_BASE
    records = []
    for w3, w4, w5, w6, _ in winners:
        fixed_paid = w3 * FIXED_PRIZES[3] + w4 * FIXED_PRIZES[4] + w5 * FIXED_PRIZES[5]
        jackpot_paid = jackpot if w6 > 0 else 0.0   # winners share the jackpot equally
        records.append({"jackpot_on_offer": jackpot, "jackpot_winners": w6,
                        "fixed_paid": fixed_paid, "jackpot_paid": jackpot_paid,
                        "total_payout": fixed_paid + jackpot_paid})
        if rollover and w6 == 0:
            jackpot += ROLLOVER_SHARE * sales       # nobody won: the jackpot grows
        else:
            jackpot = JACKPOT_BASE                  # won (or no rollover rule): reset
    df = pd.DataFrame(records)
    df["sales"] = sales
    df["operator_profit"] = df["sales"] - df["total_payout"]
    return df


def var_cvar(payouts, level=0.99):
    """VaR = the payout exceeded only (1-level) of the time; CVaR = the average payout beyond VaR."""
    payouts = np.asarray(payouts)
    var = np.quantile(payouts, level)
    cvar = payouts[payouts >= var].mean()
    return var, cvar


# ---------- Part 3: betting odds and the bookmaker margin ----------
def betting_margin(odds):
    """Decimal odds for every outcome of one event -> implied probs, overround, fair probs."""
    odds = np.asarray(odds, dtype=float)
    implied = 1 / odds
    overround = implied.sum() - 1
    fair = implied / implied.sum()
    return implied, overround, fair


# ---------- Part 4: prize-structure optimisation (linear programme) ----------
from scipy.optimize import linprog


def optimise_prizes(cvar_limit, rtp_cap=0.55, min_match3=10, tickets=2_000_000,
                    n_scen=5_000, alpha=0.99, seed=0):
    """Maximise the match-5 prize subject to an RTP cap, prize ordering and a CVaR limit.

    The CVaR of the fixed-prize payout per draw is linearised with the
    Rockafellar-Uryasev formulation over simulated scenarios.
    Returns the scipy result; res.x[:3] are the prizes (x3, x4, x5), res.x[3] is the VaR.
    """
    p3, p4, p5, p6 = (match_probability(k) for k in (3, 4, 5, 6))
    rng = np.random.default_rng(seed)
    probs = [p3, p4, p5, 1 - p3 - p4 - p5]
    W = rng.multinomial(tickets, probs, size=n_scen)[:, :3].astype(float)   # winners per tier
    S = n_scen
    n = 4 + S                                    # variables: x3, x4, x5, t, u_1..u_S
    c = np.zeros(n)
    c[2] = -1.0                                  # linprog minimises, so minimise -x5

    rows, rhs = [], []
    r = np.zeros(n); r[:3] = [p3, p4, p5]
    rows.append(r); rhs.append(rtp_cap * TICKET_PRICE - p6 * JACKPOT_BASE)   # RTP cap
    r = np.zeros(n); r[0], r[1] = 2, -1
    rows.append(r); rhs.append(0)                                           # x4 >= 2 x3
    r = np.zeros(n); r[1], r[2] = 5, -1
    rows.append(r); rhs.append(0)                                           # x5 >= 5 x4
    r = np.zeros(n); r[3] = 1; r[4:] = 1 / ((1 - alpha) * S)
    rows.append(r); rhs.append(cvar_limit)                                  # CVaR limit

    B = np.zeros((S, n))                         # W_s x - t - u_s <= 0 for every scenario
    B[:, :3] = W
    B[:, 3] = -1
    B[np.arange(S), 4 + np.arange(S)] = -1

    A_ub = np.vstack([np.array(rows), B])
    b_ub = np.concatenate([rhs, np.zeros(S)])
    bounds = [(min_match3, None), (0, None), (0, None), (None, None)] + [(0, None)] * S
    return linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
