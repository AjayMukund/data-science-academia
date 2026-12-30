"""Galton's ox: how far off is one guess, and an average of ten or a hundred? From his published table of 787 guesses."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); TRUE, MEAN, SD = 1197, 1197, 61.895   # Wallis 2014; Pearson 1924
p = np.arange(5, 100, 5); v = np.array([1074,1109,1126,1148,1162,1174,1181,1188,1197,1208,1214,1219,1225,1230,1236,1243,1254,1267,1293])  # Galton 1907, median corrected
fine = np.interp(np.linspace(5, 95, 9001), p, v); e = np.abs(fine - TRUE)
# share of guesses within x lb, counting the unseen outer 10% as misses
r = dict(true=TRUE, mean=MEAN, median=1208, guesses=787, kg=TRUE * .45359237, middle_half=[1162, 1236],
  typical_miss=float(np.sort(np.r_[e, np.full(1000, 999.)])[len(e) // 2 + 500]), pct_off_over_100=float((np.r_[e, np.full(1000, 999.)] > 100).mean() * 100))
for n in (1, 10, 100, 787): r['normal_typical_miss_%d' % n] = .6745 * SD / n ** .5
rng = np.random.default_rng(2027)   # guesses rebuilt from the table; straight-line tails to 5% steps beyond it, re-centred to the known mean and spread
g = np.interp(rng.random(1_000_000) * 100, np.r_[0, p, 100], np.r_[1000, v, 1360]); g = (g - g.mean()) / g.std() * SD + MEAN
for n in (1, 10, 100): r['sim_typical_miss_%d' % n] = float(np.median(np.abs(g[:len(g) // n * n].reshape(-1, n).mean(1) - TRUE)))
r['shout'] = dict(shouted=1297, new_average=(MEAN + 1297) / 2, out_by=(MEAN + 1297) / 2 - TRUE)
json.dump(r, open(H + '/results.json', 'w'), indent=1); print(json.dumps(r, indent=1))
