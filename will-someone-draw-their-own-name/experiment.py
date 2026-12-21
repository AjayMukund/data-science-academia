"""Secret Santa: chance at least one person draws their own name. Exact (derangements) + simulation.
numpy only, seed 2512. Writes results.json."""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2512)

def derange(n):
    d = [1, 0]
    for k in range(2, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    return d[n]

exact = {n: 1 - derange(n) / math.factorial(n) for n in range(2, 31)}
TRIALS = 1_000_000
sim = {}
for n in (3, 5, 10, 20, 50):
    p = np.argsort(rng.random((TRIALS, n)), axis=1)
    fixed = (p == np.arange(n)).sum(axis=1)
    sim[n] = {"at_least_one": float((fixed > 0).mean() * 100), "mean_self_draws": float(fixed.mean()),
              "exactly_one": float((fixed == 1).mean() * 100), "two_plus": float((fixed >= 2).mean() * 100)}
# redraw until nobody has themselves: tries needed (office of 10)
n, tries = 10, []
for _ in range(200_000):
    t = 1
    while (np.argsort(rng.random(n)) == np.arange(n)).any():
        t += 1
    tries.append(t)
tries = np.array(tries)
res = {"exact_pct": {str(k): round(v * 100, 3) for k, v in exact.items()}, "limit_pct": round((1 - 1 / math.e) * 100, 3),
       "sim": {str(k): v for k, v in sim.items()}, "trials": TRIALS,
       "redraw_n10": {"mean_tries": float(tries.mean()), "first_try_ok_pct": float((tries == 1).mean() * 100),
                      "three_plus_pct": float((tries >= 3).mean() * 100)}}
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
