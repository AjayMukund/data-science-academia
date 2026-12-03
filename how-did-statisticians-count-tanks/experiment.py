"""How did statisticians count German tanks from serial numbers? (the German tank problem)
Historic figures: Ruggles & Brodie 1947 (JASA 42:72), as tabled on Wikipedia's "German tank problem".
We re-run the method: capture k tanks at random from a true run of N serials, estimate N three ways,
repeat 100,000 times. Plain numpy."""
import os, json
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
HIST = [("June 1940", 169, 1000, 122), ("June 1941", 244, 1550, 271), ("August 1942", 327, 1550, 342)]  # stat, intel, records
rng = np.random.default_rng(1944)
R = {"history": [dict(month=m, maths=s, spies=i, records=r, maths_off=s - r, spies_x=round(i / r, 1)) for m, s, i, r in HIST]}

# the textbook example: four captured tanks
cap = [19, 40, 42, 60]; m, k = max(cap), len(cap)
R["example"] = dict(serials=cap, biggest=m, estimate=m + m / k - 1, gap=round(m / k - 1, 1))

def trial(N, k, T=100_000):
    s = np.sort(np.array([rng.choice(N, k, replace=False) + 1 for _ in range(T)]), axis=1)
    mx = s[:, -1]
    est = {"biggest seen": mx.astype(float), "twice the average": 2 * s.mean(1) - 1, "biggest + average gap": mx + mx / k - 1}
    out = {}
    for name, e in est.items():
        err = e - N
        out[name] = dict(mean=round(float(e.mean()), 1), mean_error=round(float(err.mean()), 1),
                         typical_miss=round(float(np.median(np.abs(err))), 1),
                         within_10pct=round(float(np.mean(np.abs(err) <= 0.1 * N)) * 100, 1),
                         under=round(float(np.mean(e < N)) * 100, 1))
    return out

N = 342   # August 1942, German records
R["N"] = N
R["by_k"] = {k: trial(N, k) for k in (4, 10, 20, 50)}
# with k = 10, how far apart are a few individual runs (to show spread on screen)
runs = [np.sort(rng.choice(N, 10, replace=False) + 1) for _ in range(5)]
R["sample_runs_k10"] = [dict(serials=r.tolist(), biggest=int(r[-1]), estimate=round(r[-1] + r[-1] / 10 - 1, 1)) for r in runs]
# histograms for the on-screen test (k = 10): biggest seen vs biggest + gap, bins of 10 from 200 to 500
s10 = np.sort(np.array([rng.choice(N, 10, replace=False) + 1 for _ in range(100_000)]), axis=1); mx = s10[:, -1]
edges = list(range(200, 510, 10))
R["hist_k10"] = dict(edges=edges, biggest=np.histogram(mx, edges)[0].tolist(), plus_gap=np.histogram(mx + mx / 10 - 1, edges)[0].tolist())
json.dump(R, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
