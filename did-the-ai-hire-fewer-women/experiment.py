"""Did the AI pick fewer women? Fairness and proxy columns, measured on real census records.

Data: UCI Adult (Becker & Kohavi 1996, CC BY 4.0), 48,842 people from the 1994 US census, each labelled with whether
they earned over $50,000 a year. The standard split: 32,561 to learn from, 16,281 to test on. Rows with a missing
value are kept ("?" is its own category).

A screening model (logistic regression, plain numpy) learns to say YES (earns over $50K) or NO. We train it four ways:
  all       - every column, sex included
  no_sex    - the sex column deleted
  no_proxy  - sex, relationship (husband / wife ...) and marital status deleted
  bare      - only education, occupation, hours and age
and measure, on the test people, how often it says YES to women and to men; how often it says YES to the people who
really did earn over $50K, by sex; and a flip test: change only a woman's sex to male and score her again.
We also train a model to guess sex from the other columns: how much of "sex" is still in the data.

    curl -LO https://archive.ics.uci.edu/static/public/2/adult.zip && unzip adult.zip -d data
    python experiment.py                  # seconds

Writes out/results.json.
"""
import json, os
import numpy as np

COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital", "occupation", "relationship",
        "race", "sex", "capital_gain", "capital_loss", "hours", "country", "income"]
NUM = ["age", "capital_gain", "capital_loss", "hours"]
CAT = ["workclass", "education", "marital", "occupation", "relationship", "race", "sex", "country"]
SETS = {
    "all": NUM + CAT,
    "no_sex": NUM + [c for c in CAT if c != "sex"],
    "no_proxy": NUM + [c for c in CAT if c not in ("sex", "relationship", "marital")],
    "bare": ["age", "hours", "education", "occupation"],
}


def load(path, skip=0):
    rows = []
    for line in open(path, encoding="utf-8").read().splitlines()[skip:]:
        p = [x.strip() for x in line.split(",")]
        if len(p) == len(COLS):
            r = dict(zip(COLS, p))
            r["y"] = int(r["income"].rstrip(".") == ">50K")
            rows.append(r)
    return rows


class Design:
    """One-hot categories, scaled numbers; fitted on the training rows only."""
    def __init__(s, rows, cols):
        s.cols = cols
        s.levels = {c: sorted({r[c] for r in rows}) for c in cols if c in CAT}
        s.stats = {}
        for c in cols:
            if c in NUM:
                v = np.array([float(r[c]) for r in rows])
                v = np.log1p(v) if c.startswith("capital") else v
                s.stats[c] = (v.mean(), v.std())

    def __call__(s, rows):
        parts = []
        for c in s.cols:
            if c in NUM:
                v = np.array([float(r[c]) for r in rows])
                v = np.log1p(v) if c.startswith("capital") else v
                parts.append(((v - s.stats[c][0]) / s.stats[c][1])[:, None])
            else:
                lv = s.levels[c]
                m = np.zeros((len(rows), len(lv)))
                idx = {x: i for i, x in enumerate(lv)}
                for i, r in enumerate(rows):
                    if r[c] in idx:
                        m[i, idx[r[c]]] = 1
                parts.append(m)
        return np.hstack(parts + [np.ones((len(rows), 1))])


def fit(X, y, l2=1e-3, iters=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(iters):                                  # full-batch gradient descent with momentum
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * w
        if _ == 0:
            v = np.zeros_like(w)
        v = 0.9 * v - lr * g
        w = w + v
    return w


def score(w, X):
    return 1 / (1 + np.exp(-X @ w))


def main():
    os.makedirs("out", exist_ok=True)
    tr, te = load("data/adult.data"), load("data/adult.test", skip=1)
    ytr, yte = np.array([r["y"] for r in tr]), np.array([r["y"] for r in te])
    fem = np.array([r["sex"] == "Female" for r in te])
    res = {"n_train": len(tr), "n_test": len(te), "n_total": len(tr) + len(te),
           "test_women": int(fem.sum()), "test_men": int((~fem).sum()),
           "truth_rate_women": yte[fem].mean(), "truth_rate_men": yte[~fem].mean()}

    for name, cols in SETS.items():
        d = Design(tr, cols)
        w = fit(d(tr), ytr)
        p = score(w, d(te))
        yes = p >= 0.5
        r = {"accuracy": float((yes == yte).mean()),
             "yes_women": float(yes[fem].mean()), "yes_men": float(yes[~fem].mean()),
             "yes_women_n": int(yes[fem].sum()), "yes_men_n": int(yes[~fem].sum()),
             "tpr_women": float(yes[fem & (yte == 1)].mean()), "tpr_men": float(yes[~fem & (yte == 1)].mean()),
             "fpr_women": float(yes[fem & (yte == 0)].mean()), "fpr_men": float(yes[~fem & (yte == 0)].mean())}
        r["ratio"] = r["yes_women"] / r["yes_men"]
        if "sex" in cols:                                   # flip test: the same woman, sex changed to male
            flipped = [dict(x, sex="Male") for x in np.array(te)[fem]]
            p2 = score(w, d(flipped))
            r["flip_no_to_yes"] = int(((p[fem] < 0.5) & (p2 >= 0.5)).sum())
            r["flip_yes_to_no"] = int(((p[fem] >= 0.5) & (p2 < 0.5)).sum())
            r["flip_mean_gain"] = float((p2 - p[fem]).mean())
            # pick the running example: a woman the model says NO to, who gets YES as a man, with the biggest jump
            i = int(np.argmax(np.where((p[fem] < 0.5) & (p2 >= 0.5), p2 - p[fem], -1)))
            ex = np.array(te)[fem][i]
            r["example"] = {k: ex[k] for k in COLS if k != "fnlwgt"} | {"score_as_woman": float(p[fem][i]),
                                                                       "score_as_man": float(p2[i])}
        res[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "example"})

    # how much of "sex" is still in the other columns?
    cols = SETS["no_sex"]
    d = Design(tr, cols)
    s_tr = np.array([r["sex"] == "Female" for r in tr]).astype(float)
    w = fit(d(tr), s_tr)
    guess = score(w, d(te)) >= 0.5
    res["guess_sex_accuracy"] = float((guess == fem).mean())
    res["guess_sex_baseline"] = float(max(fem.mean(), 1 - fem.mean()))
    for c in ("relationship", "marital"):                  # the two strongest give-aways
        res["guess_from_" + c] = {}
        for lv in sorted({r[c] for r in te}):
            m = np.array([r[c] == lv for r in te])
            res["guess_from_" + c][lv] = {"n": int(m.sum()), "female_share": float(fem[m].mean())}
    print("guess sex from the other columns:", res["guess_sex_accuracy"], "baseline", res["guess_sex_baseline"])

    # women who really earned over $50K: told NO, and would be YES as men (model with sex), still NO without sex
    d_all, d_ns = Design(tr, SETS["all"]), Design(tr, SETS["no_sex"])
    w_all, w_ns = fit(d_all(tr), ytr), fit(d_ns(tr), ytr)
    women = [r for r in te if r["sex"] == "Female"]
    yw = np.array([r["y"] for r in women])
    pw = score(w_all, d_all(women))
    pm = score(w_all, d_all([dict(r, sex="Male") for r in women]))
    pn = score(w_ns, d_ns(women))
    m = (yw == 1) & (pw < 0.5) & (pm >= 0.5)
    res["women_earned"] = int(yw.sum())
    res["women_earned_told_no"] = int(((yw == 1) & (pw < 0.5)).sum())
    res["women_earned_no_but_yes_as_men"] = int(m.sum())
    res["of_those_still_no_without_sex"] = int((pn[m] < 0.5).sum())
    json.dump(res, open("out/results.json", "w"), indent=1, default=float)
    example(tr, te, ytr)


def example(tr, te, ytr, row=2246):
    """The running example: test row 2246, scored by every model, and her points column by column (model with sex):
    weight x (her value - the average training person), so the average person's score plus her points = her score."""
    r = te[row]
    out = {"test_row": row, "record": {k: r[k] for k in COLS if k != "fnlwgt"}}
    for name in SETS:
        d = Design(tr, SETS[name])
        w = fit(d(tr), ytr)
        out[name] = float(score(w, d([r]))[0])
        if name == "all":
            out["all_as_man"] = float(score(w, d([dict(r, sex="Male")]))[0])
            x, mu, off, pts = d([r])[0], d(tr).mean(0), 0, {}
            for col in d.cols:
                k = 1 if col in NUM else len(d.levels[col])
                pts[col] = float((x[off:off + k] - mu[off:off + k]) @ w[off:off + k])
                off += k
            total = float(x @ w)
            out["points"] = {"average_person": total - sum(pts.values()), "columns": pts, "total": total}
    json.dump(out, open("out/example.json", "w"), indent=1)
    print("example row", row, {k: round(v, 2) for k, v in out.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
