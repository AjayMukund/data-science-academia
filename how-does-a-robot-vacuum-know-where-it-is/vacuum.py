"""How does a robot vacuum find itself on its map? Guesses that disagree with its sensors die out (a particle filter).
Usage: python vacuum.py [out.json]. A flat drawn in 10 cm squares; the robot turns, rolls and measures the distance to the wall in 4 directions, all with errors."""
import json, sys
import numpy as np

PLAN = """
##############################
#.........#.........#........#
#.........#.........#........#
#.........#.........#........#
#..................##........#
#.........#.........#........#
#.........#..................#
#.........#.........#........#
####.######.........######.###
#.........#.........#........#
#.........###.#######........#
#............................#
#.........#.........#........#
#.........#..###....#........#
#.........#..###....#........#
#.........#.........#........#
##############################""".strip().split("\n")
MIRROR = """
##############################
#.............##.............#
#.............##.............#
#.............##.............#
#.............##.............#
#............................#
#............................#
#.............##.............#
#.............##.............#
#.............##.............#
#.............##.............#
##############################""".strip().split("\n")
CELL = .4       # metres
def grid(p): return np.array([[c == "#" for c in r] for r in p])
def ray(G, x, y, a, far=6., step=.1):
    d = np.full(x.shape, far); live = np.ones(x.shape, bool)
    for s in np.arange(step, far, step):
        i = np.clip(((y + s * np.sin(a)) / CELL).astype(int), 0, G.shape[0] - 1); j = np.clip(((x + s * np.cos(a)) / CELL).astype(int), 0, G.shape[1] - 1)
        h = live & G[i, j]; d[h] = s; live &= ~h
        if not live.any(): break
    return d
TABLE = {}
def look(G, x, y, a, fine=.05, turns=120):
    """the map's own distances, worked out once: to the nearest 5 cm and 3 degrees"""
    k = G.tobytes()
    if k not in TABLE:
        yy, xx = np.meshgrid(np.arange(G.shape[0] * CELL / fine) * fine + fine / 2, np.arange(G.shape[1] * CELL / fine) * fine + fine / 2, indexing="ij")
        TABLE[k] = np.stack([ray(G, xx.ravel(), yy.ravel(), q * 2 * np.pi / turns).reshape(xx.shape) for q in range(turns)]).astype("float32")
    D = TABLE[k]; return D[np.round(a / (2 * np.pi) * turns).astype(int) % turns, np.clip((y / fine).astype(int), 0, D.shape[1] - 1), np.clip((x / fine).astype(int), 0, D.shape[2] - 1)]
def free(G, n, rng):
    f = np.argwhere(~G); k = f[rng.integers(len(f), size=n)]; return (k[:, 1] + rng.random(n)) * CELL, (k[:, 0] + rng.random(n)) * CELL, rng.random(n) * 2 * np.pi
inside = lambda G, x, y: ~G[np.clip((y / CELL).astype(int), 0, G.shape[0] - 1), np.clip((x / CELL).astype(int), 0, G.shape[1] - 1)]
LOOK = np.array([0, .5, 1, 1.5]) * np.pi
def drive(G, seed, N=12000, M=1500, steps=30, lift=None, keep=False, spread=.03, restart=False):
    """N guesses to begin with, M once the first looks have thinned them; restart = begin again when no guess fits what it sees, three looks running"""
    rng = np.random.default_rng(seed); X = [v[:1] for v in free(G, 1, rng)]; px, py, pa = free(G, N, rng); err, snaps, bad, since = [], [], 0, 0
    for t in range(steps):
        if lift is not None and t == lift: X = [v[:1] for v in free(G, 1, rng)]
        ahead = ray(G, X[0], X[1], X[2])[0]; turn = 0. if ahead > .7 else rng.uniform(.5, 1.5) * np.pi; go = min(.35, max(0., ray(G, X[0], X[1], X[2] + turn)[0] - .25))
        X = [X[0] + go * np.cos(X[2] + turn), X[1] + go * np.sin(X[2] + turn), X[2] + turn]
        seen = np.array([ray(G, X[0], X[1], X[2] + l)[0] for l in LOOK]) + rng.normal(0, .05, 4)
        n = len(px); g = go + rng.normal(0, .04, n); pa = pa + turn + rng.normal(0, .05, n); px, py = px + g * np.cos(pa), py + g * np.sin(pa)
        ok = inside(G, px, py); e = np.stack([look(G, px, py, pa + l) for l in LOOK], 1) - seen; w = np.exp(-(np.minimum(np.abs(e), .8) ** 2).sum(1) / (2 * .3 ** 2)) * ok + 1e-12; w /= w.sum()
        q = N if since < 2 else M; since += 1; k = np.searchsorted(np.cumsum(w), (rng.random() + np.arange(q)) / q).clip(0, n - 1); px, py, pa = px[k] + rng.normal(0, spread, q), py[k] + rng.normal(0, spread, q), pa[k] + rng.normal(0, .03, q)
        if restart:
            bad = bad + 1 if since > 5 and np.median(np.abs(e).mean(1)) > .35 else 0
            if bad == 3: px, py, pa = free(G, N, rng); bad = since = 0
        m = np.median(px), np.median(py); near = np.hypot(px - X[0], py - X[1]) < .5; err.append((float(np.hypot(m[0] - X[0][0], m[1] - X[1][0])), float(near.mean())))
        if keep: snaps.append(dict(robot=[round(float(v[0]), 2) for v in X], seen=seen.round(2).tolist(), guesses=np.stack([px, py], 1)[rng.choice(q, 300, replace=False)].round(2).tolist()))
    return err, snaps
def found(err):       # first step from which at least 85% of the guesses stay within half a metre
    good = [n > .85 for _, n in err]
    for t in range(len(good)):
        if all(good[t:]): return t + 1
R = {}; G, H = grid(PLAN), grid(MIRROR); runs = 100; print("flat %.1f x %.1f m, floor %.0f m2" % (G.shape[1] * CELL, G.shape[0] * CELL, (~G).sum() * CELL ** 2))
for name, g, kw in (("flat", G, {}), ("flat, 300 guesses", G, dict(N=300, M=300)), ("mirror rooms", H, {}), ("lifted at 15", G, dict(lift=15, steps=45)), ("lifted at 15, may start over", G, dict(lift=15, steps=45, restart=True)), ("flat, may start over", G, dict(restart=True))):
    E = [drive(g, s, **kw)[0] for s in range(runs)]; F = [found(e) for e in E]; f = sorted(x for x in F if x)
    R[name] = dict(runs=runs, found=len(f), median_steps=float(np.median(f)) if f else None, one_look=float(np.mean([e[0][1] for e in E])), after=[float(np.mean([e[t][1] for e in E])) for t in (0, 1, 2, 4, 9, 14, 19, 29)], end_right=sum(e[-1][1] > .85 for e in E), end_error=float(np.median([e[-1][0] for e in E])), end_wrong=sum(e[-1][1] < .1 for e in E)); print(name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R[name].items() if k != "after"}, "near the truth after 1,2,3,5,10,15,20,30:", [round(v, 2) for v in R[name]["after"]], flush=True)
s = next(s for s in range(50) if (f := found(drive(G, s)[0])) and 8 <= f <= 16); R["show"] = dict(seed=s, plan=PLAN, snaps=drive(G, s, keep=True)[1]); R["mirror_plan"] = MIRROR
json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "vacuum.json", "w"))
