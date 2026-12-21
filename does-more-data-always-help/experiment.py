"""Does more data always make an AI better? A learning curve, measured.

Data: the Large Movie Review Dataset (Maas et al., ACL 2011; "IMDb"), 25,000 training and 25,000 test reviews,
half positive, half negative (parquet copy of stanfordnlp/imdb on Hugging Face).

Task: positive or negative? For each training size n (20 ... 25,000), draw n training reviews (balanced, 5 random
draws), build the vocabulary from those reviews only, train, and score on all 25,000 test reviews.
Models (plain numpy/scipy): multinomial naive Bayes on word counts; logistic regression on word presence
(L2, fitted with L-BFGS). Also tracks one short test review through every size.

    python experiment.py          # a few minutes on CPU
Writes out/results.json.
"""
import json, os, re, time
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
SIZES = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 25000]
SEEDS = 5


def load(split):
    t = pq.read_table(os.path.join(HERE, "download", split + ".parquet")).to_pydict()
    return t["text"], np.array(t["label"])


def words(t):
    return re.findall(r"[a-z']+", t.lower().replace("<br />", " "))


tr_text, tr_y = load("train"); te_text, te_y = load("test")
tr_w = [words(t) for t in tr_text]; te_w = [words(t) for t in te_text]


def matrix(docs, vocab):
    rows, cols, vals = [], [], []
    for i, d in enumerate(docs):
        c = {}
        for w in d:
            j = vocab.get(w)
            if j is not None:
                c[j] = c.get(j, 0) + 1
        rows += [i] * len(c); cols += list(c); vals += list(c.values())
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float64)


def nb(Xtr, y, Xte):
    lp = []
    for c in (0, 1):
        cnt = np.asarray(Xtr[y == c].sum(0)).ravel() + 1.0
        lp.append(np.log(cnt / cnt.sum()))
    s = Xte @ (lp[1] - lp[0])
    return (s > 0).astype(int), s


def logreg(Xtr, y, Xte, lam=1.0):
    Xb = (Xtr > 0).astype(np.float64); Xt = (Xte > 0).astype(np.float64)
    d = Xb.shape[1]; yy = 2.0 * y - 1

    def f(wb):
        w, b = wb[:d], wb[d]
        z = Xb @ w + b; m = yy * z
        loss = np.logaddexp(0, -m).sum() + 0.5 * lam * w @ w
        g = -yy / (1 + np.exp(m))
        return loss, np.concatenate([Xb.T @ g + lam * w, [g.sum()]])
    r = minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    s = Xt @ r.x[:d] + r.x[d]
    return (s > 0).astype(int), s


# the running example: a short test review, tracked through every size
short = sorted(range(len(te_text)), key=lambda i: len(te_w[i]))
EX = [i for i in short if 25 <= len(te_w[i]) <= 45][:40]

rng = np.random.default_rng(0)
pos_idx = np.where(tr_y == 1)[0]; neg_idx = np.where(tr_y == 0)[0]
res = {"sizes": SIZES, "nb": {}, "lr": {}, "vocab": {}, "examples": {str(i): {"text": te_text[i], "label": int(te_y[i])} for i in EX}}
track = {str(i): {} for i in EX}
t0 = time.time()
for n in SIZES:
    accs = {"nb": [], "lr": []}; vs = []
    for s in range(SEEDS if n < 25000 else 1):
        pick = np.concatenate([rng.choice(pos_idx, n // 2, replace=False), rng.choice(neg_idx, n // 2, replace=False)])
        vocab = {}
        for i in pick:
            for w in tr_w[i]:
                if w not in vocab:
                    vocab[w] = len(vocab)
        vs.append(len(vocab))
        Xtr = matrix([tr_w[i] for i in pick], vocab); Xte = matrix(te_w, vocab)
        for name, fn in (("nb", nb), ("lr", logreg)):
            pred, sc = fn(Xtr, tr_y[pick], Xte)
            accs[name].append(float((pred == te_y).mean()))
            if s == 0 and name == "lr":
                for i in EX:
                    track[str(i)][str(n)] = int(pred[i])
    for name in ("nb", "lr"):
        res[name][str(n)] = {"mean": round(float(np.mean(accs[name])), 4), "min": round(min(accs[name]), 4),
                             "max": round(max(accs[name]), 4), "runs": len(accs[name])}
    res["vocab"][str(n)] = int(np.mean(vs))
    print(n, res["nb"][str(n)]["mean"], res["lr"][str(n)]["mean"], res["vocab"][str(n)], "%.0fs" % (time.time() - t0), flush=True)
res["track_lr"] = track
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
