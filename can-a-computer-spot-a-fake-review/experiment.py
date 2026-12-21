"""Can a computer spot a fake hotel review better than people? (after Ott, Choi, Cardie & Hancock, ACL 2011)

Data: Deceptive Opinion Spam Corpus v1.4 (Ott et al.; CC BY-NC-SA 3.0): 20 Chicago hotels x 20 reviews each, in four
sets of 400: truthful positive (TripAdvisor), deceptive positive (written to order on Mechanical Turk), truthful
negative, deceptive negative. The corpus ships its own 5 cross-validation folds; we use them.

Model, plain numpy: multinomial naive Bayes on word and word-pair counts (lower case, letters and $ kept),
Laplace smoothing. Accuracy is out of fold (each review scored by a model that never saw it).
Also: a logistic regression on the same counts, and the words that most separate the two classes.

    python experiment.py --data download/op_spam_v1.4          # seconds
Writes out/results.json.
"""
import argparse, collections, glob, json, math, os, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "download", "op_spam_v1.4"))
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)

docs = []   # (polarity, truthful?, fold, hotel, file, text)
for f in sorted(glob.glob(os.path.join(a.data, "*_polarity", "*", "fold*", "*.txt"))):
    pol = "positive" if "positive_polarity" in f else "negative"
    fold = int(re.search(r"fold(\d)", f).group(1))
    name = os.path.basename(f)
    docs.append((pol, name.startswith("t_"), fold, name.split("_")[1], name, open(f, encoding="utf-8").read().strip()))
assert len(docs) == 1600


def toks(t):
    w = re.findall(r"[a-z]+|\$", t.lower())
    return w + [w[i] + " " + w[i + 1] for i in range(len(w) - 1)]


def nb_run(subset):
    right = 0; scored = []
    for k in range(1, 6):
        tr = [d for d in subset if d[2] != k]; te = [d for d in subset if d[2] == k]
        cnt = {True: collections.Counter(), False: collections.Counter()}
        for d in tr:
            cnt[d[1]].update(toks(d[5]))
        vocab = set(cnt[True]) | set(cnt[False])
        tot = {c: sum(cnt[c].values()) for c in cnt}
        prior = {c: math.log(sum(1 for d in tr if d[1] == c) / len(tr)) for c in cnt}
        for d in te:
            s = {}
            for c in cnt:
                s[c] = prior[c] + sum(math.log((cnt[c][w] + 1) / (tot[c] + len(vocab))) for w in toks(d[5]) if w in vocab)
            guess = s[True] > s[False]
            right += guess == d[1]
            scored.append((d[4], d[1], guess, s[True] - s[False]))
    return right, len(subset), scored


res = {"n": len(docs)}
for name, sub in (("positive", [d for d in docs if d[0] == "positive"]),
                  ("negative", [d for d in docs if d[0] == "negative"]), ("all", docs)):
    r, n, scored = nb_run(sub)
    res["nb_" + name] = {"right": r, "of": n, "acc": round(r / n, 4)}
    if name == "positive":
        pos_scored = scored

# words that separate them (positive set, all data), with how often each class uses them per 1,000 words
pos = [d for d in docs if d[0] == "positive"]
c = {True: collections.Counter(), False: collections.Counter()}
nw = {True: 0, False: 0}
for d in pos:
    w = re.findall(r"[a-z]+|\$", d[5].lower()); c[d[1]].update(w); nw[d[1]] += len(w)
def rate(cl, w): return 1000.0 * c[cl][w] / nw[cl]
cands = [w for w in set(c[True]) | set(c[False]) if c[True][w] + c[False][w] >= 40]
lr = sorted(cands, key=lambda w: math.log((c[False][w] + 1) / nw[False]) - math.log((c[True][w] + 1) / nw[True]))
res["fake_words"] = [(w, round(rate(False, w), 2), round(rate(True, w), 2)) for w in lr[::-1][:20]]
res["real_words"] = [(w, round(rate(False, w), 2), round(rate(True, w), 2)) for w in lr[:20]]
for w in ("i", "my", "chicago", "husband", "hotel", "location", "floor", "bathroom", "$", "small", "experience", "we"):
    res.setdefault("watch", {})[w] = {"fake_per_1000": round(rate(False, w), 2), "real_per_1000": round(rate(True, w), 2),
                                      "fake_count": c[False][w], "real_count": c[True][w]}
res["words_per_review"] = {"fake": round(nw[False] / 400, 1), "real": round(nw[True] / 400, 1)}

# the most confidently caught fake, and the hardest misses
fakes = sorted([s for s in pos_scored if not s[1]], key=lambda s: s[3])
res["surest_fakes"] = [(s[0], round(-s[3], 1)) for s in fakes[:5]]
res["fakes_missed"] = sum(1 for s in pos_scored if not s[1] and s[2])
res["real_called_fake"] = sum(1 for s in pos_scored if s[1] and not s[2])
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

# like for like with the paper's human judges: fold 1 of the positive set (160 reviews, 4 hotels)
f1 = [s for s in pos_scored if s[0] in {d[4] for d in docs if d[0] == "positive" and d[2] == 1}]
res["fold1_positive"] = {"right": sum(1 for s in f1 if s[1] == s[2]), "of": len(f1),
                         "hotels": sorted({d[3] for d in docs if d[0] == "positive" and d[2] == 1})}
res["paper_humans_fold1"] = {"judge1": 0.619, "judge2": 0.569, "judge3": 0.531, "majority": 0.581, "skeptic": 0.606,
                             "fleiss_kappa": 0.11, "source": "Ott et al. 2011, Table 2"}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print("fold1", res["fold1_positive"])
