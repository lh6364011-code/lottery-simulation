# Lottery Product Simulation and Liability Analysis

How much payout risk does a jackpot rollover rule add for a lottery operator?
This project prices a hypothetical 6/49 lottery from first principles, simulates
100,000 draws to measure the operator's payout risk, optimises the prize structure
with a linear programme, and computes bookmaker margins from sports-betting odds.

*The game rules are hypothetical and do not describe any real operator.*

## Key findings

- **Expected return is $0.56 per $1 ticket (RTP 55.8%).** The match-3 tier
  contributes 63% of expected value; the jackpot only 13%.
- **A rollover rule fattens the tail.** It raises the 99% VaR of payout per draw
  from $1.99M to $7.09M, and the share of loss-making draws from 0.4% to 11.7%.
- **Prize design is a risk–RTP trade-off.** Formulated as a linear programme with a
  CVaR constraint, the highest feasible match-5 prize rises by about $920 for every
  extra $50,000 of tolerated tail risk, until the 55% RTP cap binds at $15,318
  (around a $1.23M risk limit). The solution holds out of sample.
- **Bookmaker margins** on three illustrative football matches range from 4.8% to 6.0%.

![How often does one draw cost more than X?](figures/02_exceedance.png)

| Metric (100,000 draws, 2M tickets each) | No rollover | Rollover |
|---|---|---|
| Mean payout per draw | $1.11M | $1.37M |
| Return to player | 55.4% | 68.4% |
| 99% VaR of payout | $1.99M | $7.09M |
| 99% CVaR of payout | $2.00M | $9.26M |
| Share of loss-making draws | 0.4% | 11.7% |

![Prize design frontier](figures/04_prize_frontier.png)

## Game rules

| Parameter | Value |
|---|---|
| Format | pick 6 numbers from 1–49 |
| Ticket price | $1 |
| Fixed prizes | match 3: $20 · match 4: $100 · match 5: $2,000 |
| Jackpot | starts at $1,000,000, shared equally among winners |
| Rollover | if nobody wins, 15% of sales is added to the next jackpot |

## Methods

| Notebook | Method |
|---|---|
| [01_odds](notebooks/01_odds.ipynb) | Hypergeometric probabilities, expected value per ticket |
| [02_monte_carlo](notebooks/02_monte_carlo.ipynb) | Multinomial Monte Carlo of winner counts, rollover dynamics, VaR / CVaR |
| [03_betting_margin](notebooks/03_betting_margin.ipynb) | Implied probabilities, overround, proportional normalisation |
| [04_prize_optimisation](notebooks/04_prize_optimisation.ipynb) | Linear programme with a CVaR constraint (Rockafellar–Uryasev), solved with scipy HiGHS; out-of-sample check; prize–risk frontier |

Reusable functions live in [`src/lottery.py`](src/lottery.py). Simulations use a
fixed seed (42), so results reproduce exactly.

## Limitations

- Ticket sales are held fixed; in practice large jackpots raise sales.
- Players pick numbers uniformly at random; real players favour some numbers,
  which changes how often jackpots are shared.
- The betting odds in notebook 03 are illustrative placeholders.
- The prize optimisation values only the match-5 prize, so smaller prizes stay at
  their minimums; an objective that weights tiers by player appeal would change
  the optimal structure.

## How to run

```
pip install -r requirements.txt
jupyter notebook
```

Then open the notebooks in order from the `notebooks/` folder.
