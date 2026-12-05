"""How long does a shelter cat wait for a home? (survival curves and censoring)
Data: Austin Animal Center intakes and outcomes, City of Austin Open Data Portal (data.austintexas.gov, public domain),
1 Oct 2013 to 5 May 2025. Each cat intake is paired with that cat's next outcome. Adoption is the event; a cat still
in the shelter at the data's end, or one that left another way (transfer, returned to owner, died), is censored: we
know it waited at least that long. We compare the naive average (adopted cats only) with a Kaplan-Meier curve, and
test "black cats wait longer". Needs: numpy. Downloads two CSVs (~40 MB) on first run."""
import os, csv, json, datetime as dt, urllib.request, collections
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
SRC = {"intakes": "wter-evkm", "outcomes": "9t4d-g238"}
def get(name):
    p = os.path.join(DL, name + ".csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        url = "https://data.austintexas.gov/api/views/%s/rows.csv?accessType=DOWNLOAD" % SRC[name]
        open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=600).read())
    return list(csv.DictReader(open(p, encoding="utf-8")))
def when(s):
    try: return dt.datetime.fromisoformat(s.strip()).replace(tzinfo=None)     # "2013-12-02T00:00:00-05:00": local time kept
    except ValueError: pass
    for f in ("%m/%d/%Y %I:%M:%S %p", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try: return dt.datetime.strptime(s.strip(), f)
        except ValueError: pass
    raise ValueError(s)
I, O = get("intakes"), get("outcomes")
cats_i = [r for r in I if r["Animal Type"] == "Cat"]; cats_o = [r for r in O if r["Animal Type"] == "Cat"]
END = max(when(r["DateTime"]) for r in O)
ins = collections.defaultdict(list); outs = collections.defaultdict(list)
for r in cats_i: ins[r["Animal ID"]].append((when(r["DateTime"]), r))
for r in cats_o: outs[r["Animal ID"]].append((when(r["DateTime"]), r))
stays, unmatched_old = [], 0
for aid, lst in ins.items():
    lst.sort(key=lambda x: x[0]); os_ = sorted(outs.get(aid, []), key=lambda x: x[0])
    for k, (t0, r) in enumerate(lst):
        nxt = lst[k + 1][0] if k + 1 < len(lst) else None
        o = next((x for x in os_ if x[0] >= t0 and (nxt is None or x[0] <= nxt)), None)
        if o:
            stays.append({"days": (o[0] - t0).total_seconds() / 86400, "adopted": o[1]["Outcome Type"] == "Adoption",
                          "outcome": o[1]["Outcome Type"] or "(blank)", "color": r["Color"], "age": r["Age upon Intake"], "t0": t0})
        elif nxt is None and (END - t0).days <= 180:
            stays.append({"days": (END - t0).total_seconds() / 86400, "adopted": False, "outcome": "still waiting",
                          "color": r["Color"], "age": r["Age upon Intake"], "t0": t0})
        else:
            unmatched_old += 1
def km(sub):
    """Kaplan-Meier: share NOT yet adopted after t days; returns times and survival, and the median."""
    d = np.array([s["days"] for s in sub]); e = np.array([s["adopted"] for s in sub])
    order = np.argsort(d); d, e = d[order], e[order]
    ts, surv, S, n = [0.0], [1.0], 1.0, len(d)
    i = 0
    while i < len(d):
        t = d[i]; j = i
        while j < len(d) and d[j] == t: j += 1
        ev = int(e[i:j].sum())
        if ev: S *= 1 - ev / n; ts.append(float(t)); surv.append(S)
        n -= j - i; i = j
    med = next((t for t, s in zip(ts, surv) if s <= 0.5), None)
    return ts, surv, med
def years(age):
    a = age.split()
    if len(a) < 2: return None
    n = float(a[0]); u = a[1]
    return n * {"year": 1, "years": 1, "month": 1 / 12, "months": 1 / 12, "week": 1 / 52, "weeks": 1 / 52, "day": 1 / 365, "days": 1 / 365}.get(u, np.nan)
for s in stays: s["years"] = years(s["age"])
R = {"data_end": END.date().isoformat(), "cat_intakes": len(cats_i), "stays": len(stays), "unmatched_old_dropped": unmatched_old,
     "outcomes": collections.Counter(s["outcome"] for s in stays).most_common()}
ad = [s for s in stays if s["adopted"]]
R["adopted"] = len(ad); R["naive_mean_days"] = round(float(np.mean([s["days"] for s in ad])), 1)
R["naive_median_days"] = round(float(np.median([s["days"] for s in ad])), 1)
ts, sv, med = km(stays); R["km_median_days"] = round(med, 1) if med else None
for t in (7, 30, 60, 90, 180, 365):
    R["km_not_adopted_after_%d" % t] = round(100 * sv[max(i for i, x in enumerate(ts) if x <= t)], 1)
def group(name, f):
    sub = [s for s in stays if f(s)]
    a = [s for s in sub if s["adopted"]]
    _, sv2, m2 = km(sub)
    return {"stays": len(sub), "adopted_pct": round(100 * len(a) / len(sub), 1), "naive_median": round(float(np.median([s["days"] for s in a])), 1) if a else None,
            "km_median": round(m2, 1) if m2 else None}
black = lambda s: s["color"].split("/")[0].strip() == "Black" and "/" not in s["color"]
R["by_age"] = {"kitten (<1y)": group("k", lambda s: s["years"] is not None and s["years"] < 1),
               "adult (1y+)": group("a", lambda s: s["years"] is not None and s["years"] >= 1)}
R["black_vs_other"] = {}
for agename, af in (("kitten", lambda s: s["years"] is not None and s["years"] < 1), ("adult", lambda s: s["years"] is not None and s["years"] >= 1)):
    R["black_vs_other"][agename] = {"solid black": group("b", lambda s: af(s) and black(s)),
                                    "all other colours": group("o", lambda s: af(s) and not black(s))}
R["top_colors"] = collections.Counter(s["color"] for s in stays).most_common(8)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, default=str)
for k, v in R.items(): print(k, v)
# log-rank test, solid black vs all other colours (adults and kittens separately), and the curves for the picture
def logrank(a, b):
    t = sorted(set(s["days"] for s in a + b if s["adopted"]))
    da = np.array([s["days"] for s in a]); ea = np.array([s["adopted"] for s in a])
    db = np.array([s["days"] for s in b]); eb = np.array([s["adopted"] for s in b])
    O_E = V = 0.0
    sa, sb = np.sort(da), np.sort(db)
    ev_a = collections.Counter(da[ea]); ev_b = collections.Counter(db[eb])
    for x in t:
        na = len(sa) - np.searchsorted(sa, x, "left"); nb = len(sb) - np.searchsorted(sb, x, "left")
        oa, ob = ev_a.get(x, 0), ev_b.get(x, 0); o = oa + ob; n = na + nb
        if n < 2 or o == 0: continue
        O_E += oa - o * na / n
        V += o * (na / n) * (nb / n) * (n - o) / (n - 1)
    chi = O_E ** 2 / V
    import math
    return round(chi, 1), math.erfc(math.sqrt(chi / 2))
R["logrank"] = {}
curves = {}
for agename, af in (("kitten", lambda s: s["years"] is not None and s["years"] < 1), ("adult", lambda s: s["years"] is not None and s["years"] >= 1)):
    a = [s for s in stays if af(s) and black(s)]; b = [s for s in stays if af(s) and not black(s)]
    chi, p = logrank(a, b); R["logrank"][agename] = {"chi2": chi, "p": float("%.2g" % p)}
    for nm, sub in (("black", a), ("other", b)):
        ts_, sv_, _ = km(sub)
        curves["%s_%s" % (agename, nm)] = [round(100 * sv_[max(i for i, x in enumerate(ts_) if x <= d)], 1) for d in range(0, 121, 2)]
ts_, sv_, _ = km(stays); curves["all"] = [round(100 * sv_[max(i for i, x in enumerate(ts_) if x <= d)], 1) for d in range(0, 121, 2)]
ad_d = np.array([s["days"] for s in ad]); curves["naive_adopted_only"] = [round(100 * float((ad_d > d).mean()), 1) for d in range(0, 121, 2)]
R["curves_every_2_days_to_120"] = curves
R["adopted_pct_all"] = round(100 * len(ad) / len(stays), 1)
R["censored"] = len(stays) - len(ad)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, default=str)
print(R["logrank"], R["adopted_pct_all"], R["censored"])
# the hook's other cat: solid brown tabby, by age
tabby = lambda s: s["color"].strip() == "Brown Tabby"
R["brown_tabby"] = {"kitten": group("t", lambda s: s["years"] is not None and s["years"] < 1 and tabby(s)),
                    "adult": group("t", lambda s: s["years"] is not None and s["years"] >= 1 and tabby(s))}
R["logrank_black_vs_tabby"] = {}
for agename, af in (("kitten", lambda s: s["years"] is not None and s["years"] < 1), ("adult", lambda s: s["years"] is not None and s["years"] >= 1)):
    chi, p = logrank([s for s in stays if af(s) and black(s)], [s for s in stays if af(s) and tabby(s)])
    R["logrank_black_vs_tabby"][agename] = {"chi2": chi, "p": float("%.2g" % p)}
R["years_span"] = round((END - min(s["t0"] for s in stays)).days / 365.25, 1)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, default=str)
print(R["brown_tabby"], R["logrank_black_vs_tabby"], R["years_span"])
