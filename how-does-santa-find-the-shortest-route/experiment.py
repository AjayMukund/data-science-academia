"""How would Santa find the shortest route? The travelling salesman problem, measured on the world's capitals.

Santa leaves the North Pole, visits every national capital once, and comes home. Distances are great circles
(haversine, Earth radius 6,371 km). Data: Natural Earth 1:50m populated places (public domain), adm0cap == 1:
200 capitals (a few countries have two).

  1. how many routes      - (n-1)!/2 for n stops, as a power of ten
  2. random orders        - 1,000 random routes: mean and best
  3. nearest first        - from the Pole, always fly to the closest capital not yet visited
  4. untangle (2-opt)     - reverse any stretch of the route that makes it shorter, until none does
  5. best found           - 2-opt + or-opt (move a run of 1-3 stops elsewhere) from nearest-first and from 30
                            random starts; keep the shortest
  6. lower bound          - Held-Karp 1-tree bound (subgradient): no route can be shorter than this
  7. small check          - 10 European capitals + the Pole: every route tried (10!/2 = 1,814,400), vs nearest-first

    python experiment.py --data download/places50.geojson         # a few minutes on CPU
    # download: https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_populated_places_simple.geojson
Writes out/results.json and out/routes.json (the orders, for the map).
"""
import argparse, itertools, json, math, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
ap.add_argument("--starts", type=int, default=30)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R = 6371.0

feats = json.load(open(a.data, encoding="utf-8"))["features"]
caps = sorted([f["properties"] for f in feats if f["properties"].get("adm0cap") == 1], key=lambda p: p["name"])
names = ["North Pole"] + [c["name"] for c in caps]
country = [""] + [c["adm0name"] for c in caps]
lat = np.radians([90.0] + [c["latitude"] for c in caps])
lon = np.radians([0.0] + [c["longitude"] for c in caps])
n = len(names)


def dist_matrix(la, lo):
    dla = la[:, None] - la[None]; dlo = lo[:, None] - lo[None]
    h = np.sin(dla / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None] * np.sin(dlo / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


D = dist_matrix(lat, lon)


def length(t):
    return float(D[t, np.roll(t, -1)].sum())


def nearest_first(start=0):
    left = set(range(n)) - {start}; t = [start]
    while left:
        j = min(left, key=lambda k: D[t[-1], k]); t.append(j); left.remove(j)
    return np.array(t)


def two_opt(t):
    t = t.copy(); improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a_, b_ = t[i - 1], t[i]
            c = t[i + 1:]; d = np.roll(t, -1)[i + 1:]
            gain = D[a_, b_] + D[c, d] - D[a_, c] - D[b_, d]
            k = int(np.argmax(gain))
            if gain[k] > 1e-6:
                j = i + 1 + k
                t[i:j + 1] = t[i:j + 1][::-1]; improved = True
    return t


def or_opt(t):
    t = list(t); improved = True
    while improved:
        improved = False
        for seg in (1, 2, 3):
            for i in range(1, n - seg + 1):
                s = t[i:i + seg]; prev, nxt = t[i - 1], t[(i + seg) % n]
                rem = D[prev, s[0]] + D[s[-1], nxt] - D[prev, nxt]
                rest = t[:i] + t[i + seg:]
                best = None
                for j in range(len(rest)):
                    u, v = rest[j], rest[(j + 1) % len(rest)]
                    for ss in (s, s[::-1]):
                        add = D[u, ss[0]] + D[ss[-1], v] - D[u, v]
                        if add < rem - 1e-6 and (best is None or add < best[0]):
                            best = (add, j, ss)
                if best:
                    _, j, ss = best
                    t = rest[:j + 1] + list(ss) + rest[j + 1:]
                    k = t.index(0); t = t[k:] + t[:k]; improved = True
                    break
            if improved:
                break
    return np.array(t)


def polish(t):
    prev = None
    while prev is None or length(t) < prev - 1e-6:
        prev = length(t); t = or_opt(two_opt(t))
    return t


def held_karp_bound(ub, iters=4000):
    """1-tree bound: MST over nodes 1..n-1 plus the two cheapest edges at node 0, with node penalties pi."""
    pi = np.zeros(n); best = 0.0; lam = 2.0; since = 0
    for it in range(iters):
        W = D + pi[:, None] + pi[None]
        # Prim on 1..n-1
        m = n - 1; idx = np.arange(1, n); inT = np.zeros(m, bool); inT[0] = True
        key = W[idx[0], idx].copy(); par = np.zeros(m, int); deg = np.zeros(n); total = 0.0
        key[0] = np.inf
        for _ in range(m - 1):
            k = int(np.argmin(np.where(inT, np.inf, key)))
            total += key[k]; inT[k] = True; deg[idx[k]] += 1; deg[idx[par[k]]] += 1
            upd = (~inT) & (W[idx[k], idx] < key); key[upd] = W[idx[k], idx][upd]; par[upd] = k
        two = np.argsort(W[0, 1:])[:2] + 1
        total += W[0, two].sum(); deg[0] = 2; deg[two] += 1
        val = total - 2 * pi.sum()
        if val > best + 1e-6:
            best, since = val, 0
        else:
            since += 1
            if since >= 60:
                lam *= 0.5; since = 0
        g = deg - 2
        if not g.any() or lam < 1e-4:
            break
        pi += lam * (ub - val) / float((g * g).sum()) * g
    return best


res = {"capitals": n - 1, "stops_with_pole": n}
res["routes_log10"] = round((math.lgamma(n) - math.log(2)) / math.log(10), 1)     # (n-1)!/2
rng = np.random.default_rng(0)
rand = [length(np.concatenate([[0], rng.permutation(np.arange(1, n))])) for _ in range(1000)]
res["random_mean_km"] = round(float(np.mean(rand))); res["random_best_km"] = round(float(np.min(rand)))
t0 = time.time()
nf = nearest_first(); res["nearest_first_km"] = round(length(nf))
nf2 = two_opt(nf); res["nearest_then_untangle_km"] = round(length(nf2))
best = polish(nf2); starts = [length(best)]
for s in range(a.starts):
    t = polish(two_opt(np.concatenate([[0], np.random.default_rng(100 + s).permutation(np.arange(1, n))])))
    starts.append(length(t))
    if length(t) < length(best):
        best = t
res["best_found_km"] = round(length(best)); res["starts_tried"] = len(starts)
res["starts_within_1pct"] = int(sum(x <= length(best) * 1.01 for x in starts))
res["search_secs"] = round(time.time() - t0)
lb = held_karp_bound(length(best)); res["lower_bound_km"] = round(lb)
res["gap_best_vs_bound_pct"] = round(100 * (length(best) - lb) / lb, 2)
res["nearest_vs_best_pct"] = round(100 * (res["nearest_first_km"] - length(best)) / length(best), 1)
res["random_vs_best_x"] = round(res["random_mean_km"] / length(best), 1)
res["equator_km"] = round(2 * math.pi * R)
res["best_km_per_hour_24h"] = round(length(best) / 24)
res["best_km_per_second_24h"] = round(length(best) / 86400, 1)
# the nearest-first route's worst leg (the price of greed)
legs = [(float(D[nf[i], nf[(i + 1) % n]]), names[nf[i]], names[nf[(i + 1) % n]]) for i in range(n)]
res["nearest_first_longest_legs"] = [{"km": round(k), "from": f, "to": t} for k, f, t in sorted(legs)[::-1][:3]]
res["best_longest_leg"] = max(round(float(D[best[i], best[(i + 1) % n]])) for i in range(n))
print(json.dumps(res, indent=1), flush=True)

# 7. small check: 10 European capitals + the Pole, every route
eu = ["London", "Paris", "Berlin", "Madrid", "Rome", "Vienna", "Warsaw", "Stockholm", "Athens", "Lisbon"]
ids = [0] + [names.index(c) for c in eu]
Ds = D[np.ix_(ids, ids)]
bestS, cnt = None, 0
for perm in itertools.permutations(range(1, 11)):
    if perm[0] > perm[-1]:
        continue
    cnt += 1
    L = Ds[0, perm[0]] + sum(Ds[perm[i], perm[i + 1]] for i in range(9)) + Ds[perm[-1], 0]
    if bestS is None or L < bestS[0]:
        bestS = (L, perm)
left = set(range(1, 11)); cur = 0; nfL = 0; nfo = []
while left:
    j = min(left, key=lambda k: Ds[cur, k]); nfL += Ds[cur, j]; cur = j; left.remove(j); nfo.append(j)
nfL += Ds[cur, 0]
res["europe10"] = {"capitals": eu, "routes_checked": cnt, "shortest_km": round(float(bestS[0])),
                   "shortest_order": [eu[i - 1] for i in bestS[1]], "nearest_first_km": round(float(nfL)),
                   "nearest_first_order": [eu[i - 1] for i in nfo],
                   "nearest_vs_shortest_pct": round(100 * (nfL - bestS[0]) / bestS[0], 1)}
print(json.dumps(res["europe10"], indent=1))
json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
json.dump({"names": names, "country": country, "lat": np.degrees(lat).round(4).tolist(),
           "lon": np.degrees(lon).round(4).tolist(), "nearest_first": nf.tolist(),
           "nearest_untangled": nf2.tolist(), "best": best.tolist()}, open(os.path.join(a.out, "routes.json"), "w"))
