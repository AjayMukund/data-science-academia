"""What is a UK Lotto ticket worth? Format from 7 June 2026 (lottery.co.uk/lotto/changes, /lotto/faqs):
£2 a line, 6 from 59, two rounds per draw, each round 6 numbers + Bonus Ball. Fixed prizes:
2 -> £1, 3 -> £10, 4 -> £50, 5 -> £1,000, 5+B -> £1,000,000, 6 -> jackpot (shared across both rounds)."""
import json
from math import comb
from fractions import Fraction as F
import numpy as np
N = comb(59, 6)
def p(k):  # match exactly k of the 6 main numbers in one round
    return F(comb(6, k)*comb(53, 6-k), N)
p5b = F(6*1, N)                      # 5 main + the bonus is the 6th of yours... : 6 ways to miss one, bonus = it
p5 = p(5) - p5b
tiers = {"2": (p(2), 1), "3": (p(3), 10), "4": (p(4), 50), "5": (p5, 1000), "5+B": (p5b, 1_000_000), "6": (p(6), None)}
rows = {}
for t, (pr, prize) in tiers.items():
    two = 1 - (1-pr)**2              # at least once across two rounds
    rows[t] = dict(one_round_1_in=float(1/pr), two_rounds_1_in=round(float(1/two), 1), prize=prize)
    print(t, rows[t])
fixed_ev = 2*sum(float(pr)*pz for pr, pz in tiers.values() if pz)
p_jack = 2*float(p(6))
print(f"fixed-prize value per £2 line: £{fixed_ev:.4f}  ({fixed_ev/2*100:.1f}% back)")
for J in (2e6, 5e6, 10e6, 20e6):
    print(f"  jackpot £{J/1e6:.0f}M (unshared): ticket worth £{fixed_ev + p_jack*J:.3f}")
breakeven = (2 - fixed_ev)/p_jack
print(f"break-even jackpot (no sharing, no tax): £{breakeven/1e6:.1f}M")
# simulation: a lifetime of tickets (2 lines a week for 50 years), fixed prizes only
rng = np.random.default_rng(2026)
draws = 2*52*50
probs = np.array([float(tiers[t][0]) for t in ("2","3","4","5","5+B")]); pz = np.array([1,10,50,1000,1_000_000])
life = []
for _ in range(20000):
    hits = rng.multinomial(2*draws, np.append(probs, 1-probs.sum()))[:-1]   # 2 rounds per line-draw
    life.append(hits @ pz)
life = np.array(life); spent = 2*draws
print(f"lifetime: spent £{spent:,}, median won £{np.median(life):,.0f}, mean £{life.mean():,.0f}, "
      f"won more than spent {np.mean(life>spent)*100:.2f}%")
json.dump(dict(tiers=rows, fixed_ev=fixed_ev, return_pct=fixed_ev/2*100, p_jackpot_1_in=1/p_jack,
               breakeven_jackpot=breakeven, lifetime=dict(lines=draws, spent=spent,
               median_won=float(np.median(life)), mean_won=float(life.mean()),
               pct_ahead=float(np.mean(life>spent)*100))), open("results.json","w"), indent=1)
