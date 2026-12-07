"""
How fast does a new word take over? The share of a new spelling against the old one in Google Books (Ngram Viewer,
English 2019 corpus, CC BY 3.0), year by year, with a logistic (S-curve) fitted to each pair inside its window.

    python experiment.py      # fetches each term once into download/ (a few small JSON requests), writes results.json

"to-day" also matches the middle of "day-to-day", so that phrase's frequency is subtracted from it.
"""
import json, math, os, time, urllib.parse, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
Y0, Y1 = 1800, 2019
# (old, new, subtract from old, fit window)
PAIRS = [("to-day", "today", "day-to-day", (1850, 2000)),
         ("to-morrow", "tomorrow", None, (1850, 2000)),
         ("week-end", "weekend", None, (1925, 2010)),
         ("on-line", "online", None, (1975, 2019))]


def series(term):
    p = os.path.join(DL, urllib.parse.quote(term, safe="") + ".json")
    if not os.path.exists(p):
        q = urllib.parse.urlencode({"content": term, "year_start": Y0, "year_end": Y1, "corpus": "en-2019", "smoothing": 0})
        data = urllib.request.urlopen(urllib.request.Request("https://books.google.com/ngrams/json?" + q,
                                                             headers={"User-Agent": "research-script"}), timeout=60).read()
        open(p, "wb").write(data)
        time.sleep(1.0)
    d = json.load(open(p))
    assert d, "no data for %r" % term
    return np.array(d[0]["timeseries"])


def logistic(t, t0, s):
    return 1 / (1 + np.exp(-(t - t0) / s))


def fit(t, y):
    """Least squares over a grid of midpoints and widths (no scipy)."""
    best = None
    for t0 in np.arange(t[0], t[-1] + 0.01, 0.25):
        for s in np.arange(1.0, 40.0, 0.1):
            e = ((logistic(t, t0, s) - y) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, t0, s)
    e, t0, s = best
    return t0, s, 1 - e / ((y - y.mean()) ** 2).sum()


years = np.arange(Y0, Y1 + 1)
out = []
for old, new, sub, (w0, w1) in PAIRS:
    a, b = series(old), series(new)
    if sub:
        a = np.maximum(a - series(sub), 0)
    share = b / (a + b)
    m = (years >= w0) & (years <= w1)
    t, y = years[m], share[m]
    t0, s, r2 = fit(t, y)
    sm = np.convolve(share, np.ones(5) / 5, mode="same")              # 5-year mean, for the crossing years
    def first(level):
        i = np.where((sm >= level) & m)[0]
        return int(years[i[0]]) if len(i) else None
    y10, y50, y90 = first(0.10), first(0.50), first(0.90)
    def rise(lo, hi):
        """first year at `hi`, and the year after the share was last below `lo` before it: the new spellings sit on a
        floor of joined words (weekend ~10% in 1905-25, online 12-17% in 1965-77), so a 10% line is no crossing"""
        i_hi = np.where((sm >= hi) & m)[0][0]
        below = np.where((sm < lo) & m & (years < years[i_hi]))[0]
        return (int(years[below[-1] + 1]) if len(below) else None), int(years[i_hi])
    y20, y80 = rise(0.20, 0.80)
    row = {"old": old, "new": new, "window": [w0, w1], "t_mid_fit": round(float(t0), 1), "width_s": round(float(s), 2),
           "years_10_90_fit": round(2 * math.log(9) * s, 1), "r2": round(float(r2), 3),
           "year_10": y10, "year_50": y50, "year_90": y90, "years_10_90": (y90 - y10) if (y10 and y90) else None,
           "year_20": y20, "year_80": y80, "years_20_80": (y80 - y20) if y20 else None, "years_20_80_fit": round(2 * math.log(4) * s, 1),
           "share_decade": {int(d): round(float(share[(years >= d) & (years < d + 10)].mean()), 3) for d in range(w0 - w0 % 10, w1, 10)},
           "share": {int(yy): round(float(v), 4) for yy, v in zip(years, share) if w0 <= yy <= w1}}
    out.append(row)
    print("%-10s -> %-9s mid %6.1f  10-90 %4.1f y (fit) %s y (5-yr mean)  R2 %.3f  10%% %s 50%% %s 90%% %s"
          % (old, new, t0, row["years_10_90_fit"], row["years_10_90"], r2, y10, y50, y90))
    print("            20%% %s  80%% %s: %s years (fit %.1f)" % (y20, y80, row["years_20_80"], row["years_20_80_fit"]))
    print("            decades:", " ".join("%d:%.0f%%" % (d, v * 100) for d, v in row["share_decade"].items()))
json.dump({"corpus": "en-2019", "years": [Y0, Y1], "pairs": out}, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
