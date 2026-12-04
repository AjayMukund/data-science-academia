"""Why is a 5-star film with 3 reviews ranked below a 4.4 with thousands? (Bayesian average)
Data: MovieLens (GroupLens Research, files.grouplens.org), star ratings 0.5-5 from real users.
Raw mean vs Bayesian average: (C * m + sum of ratings) / (C + n), m = the mean of all ratings, C = a prior weight in
"imaginary average ratings". The test: split every film's ratings in two at random; score each film on half A; see how
well that score predicts its half-B mean. Needs: numpy. Downloads the zip on first run.
    python experiment.py [small|1m]"""
import os, sys, io, csv, json, zipfile, urllib.request
import numpy as np
WHICH = sys.argv[1] if len(sys.argv) > 1 else "small"
URL = {"small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
       "1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip"}[WHICH]
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
P = os.path.join(DL, os.path.basename(URL))
if not os.path.exists(P) or os.path.getsize(P) == 0:
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=300).read())
z = zipfile.ZipFile(P)
titles, rows = {}, []
if WHICH == "small":
    for r in csv.DictReader(io.TextIOWrapper(z.open("ml-latest-small/movies.csv"), "utf-8")):
        titles[int(r["movieId"])] = r["title"]
    for r in csv.DictReader(io.TextIOWrapper(z.open("ml-latest-small/ratings.csv"), "utf-8")):
        rows.append((int(r["movieId"]), float(r["rating"])))
else:
    for ln in io.TextIOWrapper(z.open("ml-1m/movies.dat"), "latin-1"):
        a = ln.rstrip("\n").split("::"); titles[int(a[0])] = a[1]
    for ln in io.TextIOWrapper(z.open("ml-1m/ratings.dat"), "latin-1"):
        a = ln.split("::"); rows.append((int(a[1]), float(a[2])))
mid = np.array([r[0] for r in rows]); val = np.array([r[1] for r in rows])
m = float(val.mean())
films = {}
for f, v in zip(mid, val):
    films.setdefault(int(f), []).append(v)
n = {f: len(v) for f, v in films.items()}; mean = {f: float(np.mean(v)) for f, v in films.items()}
R = {"data": WHICH, "ratings": len(rows), "films": len(films), "mean_rating": round(m, 3),
     "median_count": float(np.median(list(n.values()))), "films_1_rating": sum(1 for c in n.values() if c == 1)}
perfect = [f for f in films if mean[f] == 5.0]
R["perfect_5"] = {"films": len(perfect), "max_count": max(n[f] for f in perfect), "counts": dict(sorted(
    {str(c): sum(1 for f in perfect if n[f] == c) for c in set(n[f] for f in perfect)}.items(), key=lambda x: int(x[0])))}
top_raw = sorted(films, key=lambda f: (-mean[f], -n[f]))[:10]
R["top_raw"] = [(titles[f], round(mean[f], 2), n[f]) for f in top_raw]
def bayes(f, C, s=None, k=None):
    s = sum(films[f]) if s is None else s; k = n[f] if k is None else k
    return (C * m + s) / (C + k)
for C in (5, 10, 25, 50):
    top = sorted(films, key=lambda f: -bayes(f, C))[:10]
    R["top_bayes_C%d" % C] = [(titles[f], round(mean[f], 2), n[f], round(bayes(f, C), 2)) for f in top]
# holdout: half A scores, half B judges (films with >= 2 ratings), fixed seed
rng = np.random.default_rng(1)
A, B = {}, {}
for f, v in films.items():
    if len(v) < 2: continue
    v = np.array(v); idx = rng.permutation(len(v)); h = len(v) // 2
    A[f], B[f] = v[idx[:h]], v[idx[h:]]
mA = float(np.concatenate(list(A.values())).mean())
def err(C, keep):
    e_raw, e_b = [], []
    for f in keep:
        a, b = A[f], B[f].mean()
        e_raw.append((a.mean() - b) ** 2); e_b.append(((C * mA + a.sum()) / (C + len(a)) - b) ** 2)
    return float(np.sqrt(np.mean(e_raw))), float(np.sqrt(np.mean(e_b)))
R["holdout"] = {}
for C in (1, 2, 5, 10, 25, 50, 100):
    R["holdout"]["C%d" % C] = [round(x, 3) for x in err(C, list(A))]
bestC = min((1, 2, 3, 5, 7, 10, 15, 25, 50, 100), key=lambda C: err(C, list(A))[1]); R["best_C"] = bestC
# the hook in the holdout: films that score a perfect 5.0 on half A from <= 3 ratings - what do they get on half B?
p5 = [f for f in A if A[f].mean() == 5.0 and len(A[f]) <= 3]
R["perfect_on_A_small"] = {"films": len(p5), "B_mean": round(float(np.mean([B[f].mean() for f in p5])), 2),
                           "B_bayes_pred": round(float(np.mean([(bestC * mA + A[f].sum()) / (bestC + len(A[f])) for f in p5])), 2)}
big = [f for f in A if len(A[f]) >= 100 and 4.3 <= A[f].mean() <= 4.5]
R["around_4_4_big_on_A"] = {"films": len(big), "A_mean": round(float(np.mean([A[f].mean() for f in big])), 2) if big else None,
                            "B_mean": round(float(np.mean([B[f].mean() for f in big])), 2) if big else None}
json.dump(R, open(os.path.join(ROOT, "results_%s.json" % WHICH), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# worked example and ranks for the script (C = 2, the holdout's best weight)
C = 2
raw_rank = sorted(films, key=lambda f: (-mean[f], -n[f]))
shaw = [f for f in films if titles[f].startswith("Shawshank Redemption")][0]
R["shawshank"] = {"mean": round(mean[shaw], 2), "n": n[shaw], "raw_rank": raw_rank.index(shaw) + 1,
                  "films_above_raw": raw_rank.index(shaw), "bayes_C2": round(bayes(shaw, C), 2),
                  "bayes_rank_C2": sorted(films, key=lambda f: -bayes(f, C)).index(shaw) + 1}
R["shawshank"]["above_n"] = sorted(n[f] for f in raw_rank[:raw_rank.index(shaw)])
R["one_five_star_C2"] = round((C * m + 5) / (C + 1), 2)
R["top_bayes_C2"] = [(titles[f], round(mean[f], 2), n[f], round(bayes(f, C), 2)) for f in sorted(films, key=lambda f: -bayes(f, C))[:10]]
R["rmse_drop_pct_C2"] = round(100 * (1 - R["holdout"]["C2"][1] / R["holdout"]["C2"][0]), 1)
json.dump(R, open(os.path.join(ROOT, "results_%s.json" % WHICH), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
