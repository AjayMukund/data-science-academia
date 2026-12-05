"""If it rained today, will it rain tomorrow? (a two-state Markov chain on London rainfall)
Data: NOAA GHCN-Daily (public domain), London Heathrow daily precipitation. Two station records exist for Heathrow;
the script uses the one with more complete years. A wet day = 1.0 mm or more (the Met Office's "wet day").
We fit P(wet), P(wet | wet yesterday), P(wet | dry yesterday) on the earlier years, and test on the last ten:
the plain forecast "it rains one day in three" against the chain "it depends on today". Needs: numpy."""
import os, gzip, io, csv, json, urllib.request, collections, datetime as dt
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
STATIONS = ("UKE00107650", "UKM00003772")
def load(st):
    p = os.path.join(DL, st + ".csv.gz")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/%s.csv.gz" % st
        open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=120).read())
    out = {}
    for r in csv.reader(io.TextIOWrapper(gzip.open(p), "utf-8")):
        # ID, YYYYMMDD, ELEMENT, VALUE, MFLAG, QFLAG, SFLAG, OBS-TIME
        if r[2] == "PRCP" and r[5] == "":
            out[dt.date(int(r[1][:4]), int(r[1][4:6]), int(r[1][6:]))] = int(r[3]) / 10.0
    return out
cover = {}
for st in STATIONS:
    d = load(st); yrs = collections.Counter(k.year for k in d)
    full = sorted(y for y, n in yrs.items() if n >= 360)
    cover[st] = {"days": len(d), "first": min(d).isoformat(), "last": max(d).isoformat(), "full_years": len(full),
                 "full_from": full[0] if full else None, "full_to": full[-1] if full else None, "_data": d, "_full": full}
best = max(STATIONS, key=lambda s: cover[s]["full_years"])
D, FULL = cover[best]["_data"], cover[best]["_full"]
# every complete year (360+ days); day pairs below only count truly consecutive dates, so gaps never join
YEARS = FULL
days = sorted(k for k in D if k.year in set(FULL))
wet = {k: D[k] >= 1.0 for k in days}
pairs = [(wet[a], wet[b]) for a, b in zip(days, days[1:]) if (b - a).days == 1]
def fit(ps):
    n = collections.Counter(ps)
    pw = (n[(True, True)] + n[(False, True)]) / len(ps)
    return {"p_wet": pw, "p_wet_after_wet": n[(True, True)] / (n[(True, True)] + n[(True, False)]),
            "p_wet_after_dry": n[(False, True)] / (n[(False, True)] + n[(False, False)]), "pairs": len(ps)}
split = YEARS[-10]                      # test on the last ten complete years
train = [(wet[a], wet[b]) for a, b in zip(days, days[1:]) if (b - a).days == 1 and b.year < split]
test = [(wet[a], wet[b]) for a, b in zip(days, days[1:]) if (b - a).days == 1 and b.year >= split]
F_all, F_tr = fit(pairs), fit(train)
def brier(ps, f):
    return float(np.mean([(f(a) - b) ** 2 for a, b in ps]))
clim = lambda a: F_tr["p_wet"]
chain = lambda a: F_tr["p_wet_after_wet"] if a else F_tr["p_wet_after_dry"]
b_clim, b_chain = brier(test, clim), brier(test, chain)
# yes/no forecasts: "dry" always (the commoner day), "same as today", and the chain's call (wet if its chance > 50%)
acc = lambda ps, f: float(np.mean([f(a) == b for a, b in ps]))
R = {"station": best, "coverage": {s: {k: v for k, v in c.items() if not k.startswith("_")} for s, c in cover.items()},
     "years": [YEARS[0], YEARS[-1]], "complete_years": len(YEARS), "missing_full_years": [y for y in range(YEARS[0], YEARS[-1] + 1) if y not in YEARS], "days": len(days), "wet_threshold_mm": 1.0,
     "all": {k: round(v, 3) if isinstance(v, float) else v for k, v in F_all.items()},
     "train_years": [YEARS[0], YEARS[YEARS.index(split) - 1]], "test_years": [split, YEARS[-1]],
     "train": {k: round(v, 3) if isinstance(v, float) else v for k, v in F_tr.items()},
     "test_pairs": len(test), "brier_climatology": round(b_clim, 4), "brier_chain": round(b_chain, 4),
     "brier_skill_pct": round(100 * (1 - b_chain / b_clim), 1),
     "acc_always_dry": round(100 * acc(test, lambda a: False), 1), "acc_same_as_today": round(100 * acc(test, lambda a: a), 1),
     "acc_chain_call": round(100 * acc(test, lambda a: chain(a) > 0.5), 1)}
# wet spells: observed lengths vs what independent days, and the chain, would give
spells, n, prev = [], 0, None
for k in days:
    if prev is not None and (k - prev).days != 1 and n:      # a gap in the record ends the spell (not counted: unknown length)
        n = 0
    if wet[k]: n += 1
    elif n: spells.append(n); n = 0
    prev = k
sp = collections.Counter(spells); tot = len(spells)
p, q = F_all["p_wet"], F_all["p_wet_after_wet"]
R["spells"] = {"count": tot, "mean_len": round(float(np.mean(spells)), 2), "longest": max(spells),
               "share_5plus_observed": round(100 * sum(v for k, v in sp.items() if k >= 5) / tot, 1),
               "share_5plus_independent": round(100 * p ** 4, 1), "share_5plus_chain": round(100 * q ** 4, 1),
               "mean_len_independent": round(1 / (1 - p), 2), "mean_len_chain": round(1 / (1 - q), 2)}
# months: does the chain hold in summer and winter?
for m, nm in ((1, "jan"), (7, "jul")):
    ps = [(wet[a], wet[b]) for a, b in zip(days, days[1:]) if (b - a).days == 1 and b.month == m]
    f = fit(ps); R["month_" + nm] = {k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
for k, v in R.items(): print(k, v)
# for the pictures: the last 100 days of 2025 as wet/dry, and spell lengths 1-8+ (observed vs chain vs independent)
last = [k for k in days if k.year == YEARS[-1]][-100:]
R["sample_100"] = {"from": last[0].isoformat(), "to": last[-1].isoformat(), "wet": "".join("W" if wet[k] else "d" for k in last),
                   "consecutive": all((b - a).days == 1 for a, b in zip(last, last[1:]))}
obs = [100 * sp.get(L, 0) / tot for L in range(1, 8)] + [100 * sum(v for k, v in sp.items() if k >= 8) / tot]
geo = lambda r: [100 * (1 - r) * r ** (L - 1) for L in range(1, 8)] + [100 * r ** 7]
R["spell_lengths_1_to_8plus"] = {"observed": [round(x, 2) for x in obs], "chain": [round(x, 2) for x in geo(q)], "independent": [round(x, 2) for x in geo(p)]}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
print(R["sample_100"]); print(R["spell_lengths_1_to_8plus"])
