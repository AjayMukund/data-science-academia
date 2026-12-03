"""Why the corrector fails: classify every miss. Reuses experiment.py's definitions."""
import os, sys, json
if os.environ.get("PYTHONHASHSEED") != "1":   # same coin as experiment.py
    import subprocess; os.environ["PYTHONHASHSEED"] = "1"; sys.exit(subprocess.call([sys.executable] + sys.argv))
ROOT = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(ROOT, "experiment.py")).read().split("R = {")[0]
g = {"__file__": os.path.join(ROOT, "experiment.py")}; exec(src, g)
C, T, cands, fix, dist = g["C"], g["T"], g["cands"], g["fix_freq"], g["dist"]
b = {"fixed": 0, "right word unknown": 0, "right word 3+ edits away": 0, "picked a commoner neighbour": 0, "other": 0}
by_d = {1: [0, 0], 2: [0, 0]}
for r, w in T:
    f = fix(w); d = dist(w, r)
    if d in by_d: by_d[d][1] += 1; by_d[d][0] += f == r
    if f == r: b["fixed"] += 1
    elif r not in C: b["right word unknown"] += 1
    elif d > 2: b["right word 3+ edits away"] += 1
    elif r in cands(w): b["picked a commoner neighbour"] += 1
    else: b["other"] += 1
n = len(T); R = {"breakdown_pct": {k: round(100 * v / n, 1) for k, v in b.items()},
                 "fixed_pct_by_distance": {k: round(100 * a / t, 1) for k, (a, t) in by_d.items()}}
for w in ["futher", "wierd", "ther", "semetary", "rote", "lates"]:
    R.setdefault("cases", {})[w] = sorted(((x, C[x]) for x in cands(w)), key=lambda x: (-x[1], x[0]))[:6]
R["counts"] = {w: C[w] for w in ["further", "father", "weird", "wired", "there", "the", "wrote", "rose", "cemetery", "secretary"]}
json.dump(R, open(os.path.join(ROOT, "results_breakdown.json"), "w"), indent=1); print(json.dumps(R, indent=1))
