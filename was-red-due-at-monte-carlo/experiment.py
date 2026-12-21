"""Monte Carlo 1913: 26 blacks in a row on a single-zero wheel. Exact odds + 10 million simulated spins.
numpy only, seed 1913. Writes results.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1913)
p = 18 / 37
res = {"p_black": p, "p_26_black_from_start": p ** 26, "p_26_same_colour_from_start": 2 * p ** 26,
       "one_in_same_colour": 1 / (2 * p ** 26), "one_in_black": 1 / p ** 26}
N = 10_000_000
s = rng.integers(0, 37, N)                 # 0 = green; 1-18 red; 19-36 black (colour is what matters)
col = np.where(s == 0, 0, np.where(s <= 18, 1, 2))
# run length of black ending at each spin
blk = (col == 2).astype(np.int32)
run = np.zeros(N, np.int32)
r = 0
for i in range(N):                          # fine for 1e7 in a couple of seconds? use cumulative trick instead
    pass
idx = np.flatnonzero(blk == 0)
starts = np.concatenate(([0], idx + 1))
ends = np.concatenate((idx, [N]))
lens = ends - starts                        # lengths of black runs (0 where consecutive non-black)
res["spins"] = N
res["longest_black_run"] = int(lens.max())
# after k blacks in a row, what came next?
after = {}
pos = np.arange(N)
runlen = np.zeros(N, np.int32)
# runlen[i] = number of consecutive blacks ending at i
cs = np.cumsum(blk)
last_zero = np.maximum.accumulate(np.where(blk == 0, pos, -1))
runlen = pos - last_zero
for k in (1, 3, 5, 8, 10):
    hits = np.flatnonzero(runlen[:-1] >= k)
    nxt = col[hits + 1]
    after[str(k)] = {"cases": int(hits.size), "red_next_pct": float((nxt == 1).mean() * 100),
                     "black_next_pct": float((nxt == 2).mean() * 100), "green_next_pct": float((nxt == 0).mean() * 100)}
res["after_k_blacks"] = after
res["red_any_spin_pct"] = float((col == 1).mean() * 100)
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
