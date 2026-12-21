"""What does the teacher say about digits that are NOT 3? (the hidden lesson in the no-threes run)

Retrains the same teacher as experiment.py (same seed, same code) and reports, over the student's no-threes lessons
(every training image except the 3s), the teacher's probability for "3" at temperature T = 4 and at T = 1, by digit,
plus the single non-3 image it finds most like a 3.     python soft_threes.py     Writes out/soft_threes.json.
"""
import importlib.util, json, os, sys
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "experiment.py"), encoding="utf-8").read()
src = src[:src.index("res[\"teacher\"] =")]          # run only the setup and the teacher training
torch.set_num_threads(3)
g = {"__file__": os.path.join(HERE, "experiment.py"), "__name__": "teacher_only"}
exec(compile(src, "experiment.py", "exec"), g)
teacher, Xtr, ytr, T = g["teacher"], g["Xtr"], g["ytr"], g["T"]
with torch.no_grad():
    lg = teacher(Xtr)
pT, p1 = F.softmax(lg / T, 1), F.softmax(lg, 1)
keep = ytr != 3
out = {"T": T, "lessons": int(keep.sum()), "by_digit": {}}
for d in range(10):
    if d == 3: continue
    m = ytr == d
    out["by_digit"][d] = {"n": int(m.sum()), "mean_p3_T": round(float(pT[m, 3].mean()), 4),
                          "mean_p3_T1": round(float(p1[m, 3].mean()), 5),
                          "share_p3_T_over_5pct": round(float((pT[m, 3] > 0.05).float().mean()), 4)}
idx = torch.nonzero(keep).squeeze(1)
best = int(idx[torch.argmax(pT[idx, 3])])
out["most_three_like"] = {"index": best, "label": int(ytr[best]), "p_T": [round(float(v), 4) for v in pT[best]],
                          "p_T1": [round(float(v), 4) for v in p1[best]]}
for d in (5, 8, 2):                                   # a typical (median) example of each, for the script
    m = torch.nonzero(ytr == d).squeeze(1)
    order = m[torch.argsort(pT[m, 3])]
    med = int(order[len(order) // 2])
    out["median_%d" % d] = {"index": med, "p_T": [round(float(v), 4) for v in pT[med]]}
json.dump(out, open(os.path.join(HERE, "out", "soft_threes.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
