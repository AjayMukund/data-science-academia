"""Sticker album: 980 stickers, 7 different ones a pack, every sticker equally likely. Alone, and in a group that swaps."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); N, K, P = 980, 7, 1.25
rng = np.random.default_rng(2027)
def pack(): 
    while True:
        s = rng.integers(0, N, K)
        if len(set(s.tolist())) == K: return s
def run(g):
    """packs a person until g people who swap freely can all fill an album: every sticker seen g times"""
    c = np.zeros(N, int); short = N; k = 0; at = {}
    while short:
        for s in pack():
            if c[s] < g:
                c[s] += 1
                if c[s] == g:
                    short -= 1
                    if g == 1: at[N - short] = k + 1
        k += 1
    return k / g, at
r = {}; T = 2000; res = [run(1) for _ in range(T)]; k = np.array([x[0] for x in res])
# exact mean: sum over t of P(not finished after t packs), by the packs' Markov chain on stickers held
from math import comb
f = np.zeros(N + 1); f[0] = 1; exact = 0.; hold = np.arange(N + 1); W = np.array([[comb(N - h, j) * comb(h, K - j) / comb(N, K) if K - j <= h and j <= N - h else 0. for j in range(K + 1)] for h in hold])
for t in range(20000):
    exact += f[:N].sum(); g = np.zeros(N + 1)
    for j in range(K + 1): g[j:] += (f * W[:, j])[:N + 1 - j]
    f = g
    if f[:N].sum() < 1e-12: break
r['alone'] = dict(sim_mean=float(k.mean()), exact_mean=float(exact), cost=float(exact * P), p10=float(np.percentile(k, 10)), median=float(np.median(k)), p90=float(np.percentile(k, 90)), stickers=float(exact * K))
half = np.mean([x[1][490] for x in res]); n90 = np.mean([x[1][882] for x in res]); n979 = np.mean([x[1].get(979, x[1].get(980)) for x in res])
r['milestones_packs'] = dict(half=float(half), ninety_pct=float(n90), all_but_one=float(n979)); r['last_sticker_packs'] = N / K; r['last_cost'] = N / K * P
r['perfect'] = dict(packs=N / K, cost=N / K * P); r['swaps'] = {}
for g, T2 in ((2, 300), (5, 150), (10, 100), (30, 40)):
    m = np.mean([run(g)[0] for _ in range(T2)]); r['swaps'][g] = dict(packs_each=float(m), cost_each=float(m * P))
json.dump(r, open(H + '/results.json', 'w'), indent=1); print(json.dumps(r, indent=1))
