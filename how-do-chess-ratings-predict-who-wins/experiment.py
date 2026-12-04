"""Chess players gain or lose points after each game. How do the points predict who wins? (Elo)
Data: the Lichess open database, January 2013 (database.lichess.org, CC0): every rated standard game played that month.
Lichess rates players with Glicko-2, a descendant of Elo; we test Elo's own forecast, E = 1 / (1 + 10^(-gap/400)).
We bin games by the rating gap and compare Elo's predicted score for the stronger player with what actually happened.
Needs: numpy, zstandard. Downloads the 17 MB file on first run."""
import os, re, io, json, urllib.request
import numpy as np, zstandard
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
P = os.path.join(DL, os.path.basename(URL))
if not os.path.exists(P) or os.path.getsize(P) == 0:
    data = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=300).read()
    open(P, "wb").write(data)

games, g = [], {}
with open(P, "rb") as f:
    for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="replace"):
        m = re.match(r'\[(\w+) "(.*)"\]', line)
        if m: g[m.group(1)] = m.group(2)
        elif line.startswith("1.") or (line.strip() and not line.startswith("[") and g):
            if "WhiteElo" in g: games.append(g)
            g = {}
if g and "WhiteElo" in g: games.append(g)
res = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
rows = [(int(x["WhiteElo"]), int(x["BlackElo"]), res[x["Result"]], x["Event"].split(" http")[0].replace(" tournament", " game"),
         x["White"], x["Black"], x.get("UTCDate", "") + " " + x.get("UTCTime", "")) for x in games
        if x.get("Result") in res and x["WhiteElo"].isdigit() and x["BlackElo"].isdigit()]
E = lambda d: 1 / (1 + 10 ** (-np.asarray(d) / 400))
rows.sort(key=lambda r: r[6])
W = np.array([r[0] for r in rows]); B = np.array([r[1] for r in rows]); S = np.array([r[2] for r in rows])
gap = np.abs(W - B); hiW = W >= B
s_hi = np.where(hiW, S, 1 - S)
R = {"games": len(rows), "draw_pct": round(float(np.mean(S == 0.5)) * 100, 1),
     "white_score": round(float(S.mean()), 3), "events": {}}
for r in rows: R["events"][r[3]] = R["events"].get(r[3], 0) + 1
bins = [0, 50, 100, 150, 200, 250, 300, 400, 500, 3000]
R["by_gap"] = []
for a, b in zip(bins, bins[1:]):
    k = (gap >= a) & (gap < b) & (W != B)
    if k.sum() == 0: continue
    R["by_gap"].append(dict(gap=f"{a}-{b}", n=int(k.sum()), predicted=round(float(E(gap[k]).mean()) * 100, 1),
                            actual=round(float(s_hi[k].mean()) * 100, 1),
                            stronger_won=round(float(np.mean(s_hi[k] == 1)) * 100, 1),
                            upset=round(float(np.mean(s_hi[k] == 0)) * 100, 1), draws=round(float(np.mean(s_hi[k] == 0.5)) * 100, 1)))
# around a 200-point gap: the worked example
k = (gap >= 190) & (gap <= 210)
R["gap200"] = dict(n=int(k.sum()), predicted=round(float(E(200)) * 100, 1), actual=round(float(s_hi[k].mean()) * 100, 1),
                   stronger_won=round(float(np.mean(s_hi[k] == 1)) * 100, 1), upset=round(float(np.mean(s_hi[k] == 0)) * 100, 1))
k = (gap >= 390) & (gap <= 410)
R["gap400"] = dict(n=int(k.sum()), predicted=round(float(E(400)) * 100, 1), actual=round(float(s_hi[k].mean()) * 100, 1),
                   upset=round(float(np.mean(s_hi[k] == 0)) * 100, 1))
dec = (S != 0.5) & (W != B)
R["higher_rated_wins_decisive_pct"] = round(float(np.mean(s_hi[dec] == 1)) * 100, 1)
R["calibration_mae_pts"] = round(float(np.mean([abs(x["predicted"] - x["actual"]) for x in R["by_gap"]])), 1)
# the update rule, worked: 1500 vs 1700, K = 32 (FIDE uses 10-40; Lichess's Glicko-2 adapts it per player)
e = float(E(-200)); R["update_example"] = dict(lo=1500, hi=1700, lo_expected=round(e, 3), K=32,
                                              lo_wins=round(32 * (1 - e), 1), lo_loses=round(32 * (0 - e), 1))
# do ratings get better with experience? count each player's earlier games this month (games in time order)
seen, prior = {}, []
for r in rows:
    a, b = seen.get(r[4], 0), seen.get(r[5], 0); prior.append(min(a, b))
    seen[r[4]] = a + 1; seen[r[5]] = b + 1
prior = np.array(prior); R["players"] = len(seen)
R["by_experience_200"] = {}
for lab, lo, hi in (("both under 10 games", 0, 10), ("both 10-49", 10, 50), ("both 50+", 50, 10**9)):
    k = (prior >= lo) & (prior < hi) & (gap >= 150) & (gap < 250)
    R["by_experience_200"][lab] = dict(n=int(k.sum()), predicted=round(float(E(gap[k]).mean()) * 100, 1), actual=round(float(s_hi[k].mean()) * 100, 1))
R["by_experience_all"] = {}
for lab, lo, hi in (("both under 10 games", 0, 10), ("both 50+", 50, 10**9)):
    k = (prior >= lo) & (prior < hi) & (W != B)
    R["by_experience_all"][lab] = dict(n=int(k.sum()), gap_pts_off=round(float(np.mean(E(gap[k]) - s_hi[k])) * 100, 1))
R["rating_range"] = [int(np.percentile(np.r_[W, B], 1)), int(np.percentile(np.r_[W, B], 99))]
json.dump(R, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
