"""Do fans make the home team win? (home advantage and the empty-stadium seasons)
Data: openfootball/football.json (public domain, github.com/openfootball/football.json): every Premier League result.
Crowds were shut out from the June 2020 restart of 2019-20 through 2020-21 (a few December 2020 and May 2021 games had
up to 2,000 / 10,000 fans; counted as 'empty' here and noted in FINDINGS). We compare home win rates and points per game
with and without crowds, season by season, and ask how often a normal season looks like the empty one.
Needs: numpy. Downloads ~14 small JSON files on first run."""
import os, json, urllib.request, datetime as dt
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
SEASONS = ["%d-%02d" % (y, (y + 1) % 100) for y in range(2010, 2024)]
URL = "https://raw.githubusercontent.com/openfootball/football.json/master/%s/en.1.json"
games, FIXED = [], []
for s in SEASONS:
    p = os.path.join(DL, s + ".json")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(URL % s, headers={"User-Agent": "research-script"}), timeout=60).read())
    d = json.load(open(p, encoding="utf-8"))
    ms = d.get("matches") or [m for r in d.get("rounds", []) for m in r["matches"]]
    for m in ms:
        sc = m.get("score", {}).get("ft") or m.get("score1") and [m["score1"], m["score2"]]
        if not sc: continue
        date = m["date"]
        if date < "%s-08-01" % s[:4]:          # the 2019-20 file dates its July 2020 games as July 2019: move them a year on
            date = str(int(date[:4]) + 1) + date[4:]; FIXED.append((s, m["date"]))
        games.append((s, date, m["team1"], m["team2"], int(sc[0]), int(sc[1])))
EMPTY0, EMPTY1 = dt.date(2020, 6, 1), dt.date(2021, 6, 30)
def empty(g): return EMPTY0 <= dt.date.fromisoformat(g[1]) <= EMPTY1
def stats(gs):
    h = np.array([g[4] for g in gs]); a = np.array([g[5] for g in gs])
    n = len(gs); hw = (h > a).mean(); dr = (h == a).mean(); aw = (h < a).mean()
    return {"games": n, "home_win": round(100 * hw, 1), "draw": round(100 * dr, 1), "away_win": round(100 * aw, 1),
            "home_ppg": round(float((3 * (h > a) + (h == a)).mean()), 2), "away_ppg": round(float((3 * (h < a) + (h == a)).mean()), 2),
            "home_goals": round(float(h.mean()), 2), "away_goals": round(float(a.mean()), 2)}
R = {"games": len(games), "seasons": SEASONS, "dates_fixed": len(FIXED), "dates_fixed_seasons": sorted(set(f[0] for f in FIXED))}
crowd = [g for g in games if not empty(g)]; emp = [g for g in games if empty(g)]
R["with_crowds"] = stats(crowd); R["empty"] = stats(emp)
R["by_season"] = {s: stats([g for g in games if g[0] == s]) for s in SEASONS}
R["season_2020_21"] = R["by_season"]["2020-21"]
# how unusual: home-minus-away win gap per normal season (full crowd seasons only)
full = [s for s in SEASONS if s not in ("2019-20", "2020-21")]
gaps = {s: round(R["by_season"][s]["home_win"] - R["by_season"][s]["away_win"], 1) for s in SEASONS}
R["home_minus_away_win"] = gaps
R["normal_gap_range"] = [min(gaps[s] for s in full), max(gaps[s] for s in full)]
# permutation test: shuffle which 380 crowd-season games are 'empty'-sized, how often is home_win as low as empty's?
rng = np.random.default_rng(1)
hwin = np.array([g[4] > g[5] for g in crowd], float)
k = len(emp); obs = np.mean([g[4] > g[5] for g in emp])
sims = np.array([rng.choice(hwin, k, replace=False).mean() for _ in range(20000)])
R["perm_p_home_win_as_low"] = float((sims <= obs).mean())
R["sim_home_win_min"] = round(100 * float(sims.min()), 1)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
for k_ in ("games", "dates_fixed", "dates_fixed_seasons", "with_crowds", "empty", "home_minus_away_win", "normal_gap_range", "perm_p_home_win_as_low", "sim_home_win_min"):
    print(k_, R[k_])
for s in SEASONS: print(s, R["by_season"][s])
# the hook: one club's home league record, game by game (Liverpool at Anfield)
TEAM = [t for t in set(g[2] for g in games) if t.startswith("Liverpool")][0]
home = sorted([g for g in games if g[2] == TEAM], key=lambda g: g[1])
run, best, streak_end = 0, 0, None
for g in home:
    if g[4] >= g[5]:
        run += 1
    else:
        if run > best: best, streak_end = run, g
        run = 0
lost = [g for g in home if g[4] < g[5]]
# longest run of consecutive home defeats
cur = mx = 0; mx_games = []; cur_games = []
for g in home:
    if g[4] < g[5]:
        cur += 1; cur_games.append(g)
        if cur > mx: mx, mx_games = cur, list(cur_games)
    else:
        cur = 0; cur_games = []
R["hook"] = {"team": TEAM, "unbeaten_home_run": best, "run_ended": streak_end[1:] if streak_end else None,
             "longest_home_losing_run": mx, "losing_run": [(g[1], g[3], g[4], g[5]) for g in mx_games],
             "home_losses_2020_21": sum(1 for g in home if g[0] == "2020-21" and g[4] < g[5]),
             "home_losses_by_season": {s: sum(1 for g in home if g[0] == s and g[4] < g[5]) for s in SEASONS}}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
print(R["hook"])
# for the pictures: Liverpool's home results from the start of the 68-game run to the end of the 6 defeats, and the 20,000 draws
i_end = home.index(mx_games[-1]); seq = home[i_end - best - mx + 1: i_end + 1]
R["hook"]["sequence"] = "".join("W" if g[4] > g[5] else ("D" if g[4] == g[5] else "L") for g in seq)
R["hook"]["sequence_from"] = seq[0][1]
edges = np.arange(34.0, 58.5, 0.5)
R["perm_hist"] = {"edges": edges.tolist(), "counts": np.histogram(sims * 100, edges)[0].tolist(), "observed": round(100 * obs, 1)}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
print(R["hook"]["sequence"], len(R["hook"]["sequence"]), R["hook"]["sequence_from"], sum(R["perm_hist"]["counts"]))
