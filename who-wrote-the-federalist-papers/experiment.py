"""Who wrote the disputed Federalist Papers? Authorship from the little words (after Mosteller & Wallace, 1964).

Text: The Federalist Papers, Project Gutenberg #1404 (public domain). 85 papers: Hamilton 51, Madison 14, Jay 5,
Madison with Hamilton 3, disputed 12 (Nos. 49-58, 62, 63; this edition labels them Madison, so they are set by number).

Features: the rate per 1,000 words of each of Mosteller & Wallace's 70 function words (plus "whilst" and "while",
reported but not in the model). Model: logistic regression on standardised rates, plain numpy, L2 penalty.
Checked by leave-one-out on the 65 papers by one known author (Hamilton vs Madison), then trained on all 65 and
applied to the 12 disputed papers.

    python experiment.py          # seconds
Writes out/results.json.
"""
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
SRC = os.path.join(HERE, "download", "pg1404.txt")   # https://www.gutenberg.org/cache/epub/1404/pg1404.txt

MW70 = ("a all also an and any are as at be been but by can do down even every for from had has have her his if in "
        "into is it its may more must my no not now of on one only or our shall should so some such than that the "
        "their then there things this to up upon was were what when which who will with would your").split()
assert len(MW70) == 70
DISPUTED = set(range(49, 59)) | {62, 63}

raw = open(SRC, encoding="utf-8").read()
body = raw[raw.index("FEDERALIST No. 1\n"):raw.index("*** END OF THE PROJECT GUTENBERG")]
parts = re.split(r"\nFEDERALIST No\. (\d+)\n", "\n" + body)
papers = {}
for i in range(1, len(parts), 2):
    n, text = int(parts[i]), parts[i + 1]
    m = re.search(r"^(HAMILTON|MADISON|JAY)(, with HAMILTON)?\s*$", text, re.M)
    who = m.group(1) + (" and HAMILTON" if m.group(2) else "")
    words_ = re.findall(r"[a-z]+", text[m.end():].lower())   # the paper itself, after the author line
    if n in papers:          # a duplicated number would be a parsing error
        raise SystemExit("duplicate paper %d" % n)
    papers[n] = (who, words_)
assert len(papers) == 85, len(papers)

label = {}
for n, (who, _) in papers.items():
    if n in DISPUTED:
        label[n] = "disputed"
    elif who == "HAMILTON":
        label[n] = "Hamilton"
    elif who == "MADISON":
        label[n] = "Madison"
    elif who == "JAY":
        label[n] = "Jay"
    else:
        label[n] = "joint"
counts = {k: sum(1 for v in label.values() if v == k) for k in ("Hamilton", "Madison", "Jay", "joint", "disputed")}
assert counts == {"Hamilton": 51, "Madison": 14, "Jay": 5, "joint": 3, "disputed": 12}, counts


def rates(words_, vocab):
    c = {}
    for w in words_:
        c[w] = c.get(w, 0) + 1
    return np.array([1000.0 * c.get(v, 0) / len(words_) for v in vocab])


nums = sorted(papers)
X = np.array([rates(papers[n][1], MW70) for n in nums])
y_lab = [label[n] for n in nums]
known = [i for i, l in enumerate(y_lab) if l in ("Hamilton", "Madison")]
disp = [i for i, l in enumerate(y_lab) if l == "disputed"]
y = np.array([1.0 if y_lab[i] == "Madison" else 0.0 for i in range(len(nums))])


def fit(Xt, yt, lam=1.0, steps=4000, lr=0.1):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
    Z = (Xt - mu) / sd
    w = np.zeros(Z.shape[1]); b = 0.0
    pos = yt.mean(); cw = np.where(yt == 1, 0.5 / pos, 0.5 / (1 - pos))   # balance 51 vs 14
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = cw * (p - yt)
        w -= lr * (Z.T @ g / len(yt) + lam * w / len(yt)); b -= lr * g.mean()
    return mu, sd, w, b


def prob(model, Xq):
    mu, sd, w, b = model
    return 1 / (1 + np.exp(-(((Xq - mu) / sd) @ w + b)))


# leave-one-out on the 65 known papers
loo = []
for i in known:
    tr = [j for j in known if j != i]
    m = fit(X[tr], y[tr])
    loo.append((nums[i], y_lab[i], float(prob(m, X[i:i + 1])[0])))
loo_right = sum(1 for n, l, p in loo if (p > 0.5) == (l == "Madison"))

full = fit(X[known], y[known])
disp_p = {nums[i]: float(prob(full, X[i:i + 1])[0]) for i in disp}
joint_p = {nums[i]: float(prob(full, X[i:i + 1])[0]) for i, l in enumerate(y_lab) if l == "joint"}
mu, sd, w, b = full
top = sorted(zip(MW70, w), key=lambda t: -abs(t[1]))[:10]

# the single-word story: "upon", and whilst/while
up = MW70.index("upon")
def stat(group, word):
    idx = [i for i, l in enumerate(y_lab) if l == group]
    r = [rates(papers[nums[i]][1], [word])[0] for i in idx]
    return {"mean_per_1000": round(float(np.mean(r)), 3), "papers_with_zero": int(sum(1 for v in r if v == 0)),
            "papers": len(r), "total_uses": int(sum(papers[nums[i]][1].count(word) for i in idx)),
            "words": int(sum(len(papers[nums[i]][1]) for i in idx))}
words_story = {w_: {g: stat(g, w_) for g in ("Hamilton", "Madison", "disputed")} for w_ in ("upon", "whilst", "while", "on", "by", "to")}
upon_rule = {g: sum(1 for i, l in enumerate(y_lab) if l == g and X[i, up] > 1.0) for g in ("Hamilton", "Madison", "disputed")}
per_disputed = {n: {"words": len(papers[n][1]), "upon": papers[n][1].count("upon"), "whilst": papers[n][1].count("whilst"),
                    "while": papers[n][1].count("while"), "p_madison": round(disp_p[n], 4)} for n in sorted(disp_p)}

res = {"counts": counts, "loo_known": {"right": loo_right, "of": len(known),
       "wrong": [(n, l, round(p, 3)) for n, l, p in loo if (p > 0.5) != (l == "Madison")]},
       "disputed": per_disputed, "disputed_called_madison": sum(1 for p in disp_p.values() if p > 0.5),
       "joint_p_madison": {k: round(v, 3) for k, v in joint_p.items()},
       "top_weights_(+ = Madison)": [(t, round(float(v), 3)) for t, v in top],
       "words": words_story, "papers_with_upon_over_1_per_1000": upon_rule,
       "total_words": {g: int(sum(len(papers[nums[i]][1]) for i, l in enumerate(y_lab) if l == g)) for g in counts}}
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
