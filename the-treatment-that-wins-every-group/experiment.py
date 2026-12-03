"""
experiment.py - the treatment that wins in every group but loses overall (Simpson's paradox), worked through.

Data: Charig CR, Webb DR, Payne SR, Wickham JE (1986). "Comparison of treatment of renal calculi by open surgery,
percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy." BMJ 292:879-882, doi:10.1136/bmj.292.6524.879
(PMC1339981). Open surgery (A) vs percutaneous nephrolithotomy, "keyhole" (B), 350 patients each, by stone size
(< 2 cm small, >= 2 cm large). Used as the textbook example in Julious & Mullee (1994), BMJ 309:1480.
NOTE: counts as reproduced by Wikipedia's "Simpson's paradox" article; the 1986 scan must be checked by eye.

  1. The table, recomputed: each group, and overall.
  2. Why: who got which treatment (A mostly large stones, B mostly small).
  3. Fair comparison: both treatments on the SAME mix of stones (all 700 patients' mix).
  4. Randomise: the same 700 patients, a coin decides the treatment, success rates per stone size from the table;
     10,000 simulated trials - how often does A come out ahead overall?
Writes out/results.json.     python experiment.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
T = {"A": {"small": (81, 87), "large": (192, 263)}, "B": {"small": (234, 270), "large": (55, 80)}}
R = {"table": {}}
for t in "AB":
    s = sum(T[t][g][0] for g in T[t]); n = sum(T[t][g][1] for g in T[t])
    R["table"][t] = {g: dict(cured=c, of=n_, pct=round(100 * c / n_, 1)) for g, (c, n_) in T[t].items()}
    R["table"][t]["overall"] = dict(cured=s, of=n, pct=round(100 * s / n, 1))
R["mix"] = {t: {g: round(100 * T[t][g][1] / sum(T[t][h][1] for h in T[t]), 1) for g in T[t]} for t in "AB"}
small = T["A"]["small"][1] + T["B"]["small"][1]; large = T["A"]["large"][1] + T["B"]["large"][1]
R["patients"] = dict(small=small, large=large)
rate = {t: {g: T[t][g][0] / T[t][g][1] for g in T[t]} for t in "AB"}
R["same_mix_pct"] = {t: round(100 * (rate[t]["small"] * small + rate[t]["large"] * large) / (small + large), 1)
                     for t in "AB"}
rng = np.random.default_rng(0); wins = 0; diffs = []
size = np.array([0] * small + [1] * large)
for _ in range(10000):
    coin = rng.random(len(size)) < 0.5
    p = np.where(coin, np.where(size == 0, rate["A"]["small"], rate["A"]["large"]),
                 np.where(size == 0, rate["B"]["small"], rate["B"]["large"]))
    cured = rng.random(len(size)) < p
    a, b = cured[coin].mean(), cured[~coin].mean()
    wins += a > b; diffs.append(a - b)
R["randomised"] = dict(trials=10000, A_ahead_pct=round(100 * wins / 10000, 1),
                       mean_gap_points=round(100 * float(np.mean(diffs)), 1))
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
