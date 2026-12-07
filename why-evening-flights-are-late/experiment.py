"""
Why are evening flights more often late? Delay by scheduled departure hour, and how delay is handed from one flight
to the next by the same aircraft. US BTS Reporting Carrier On-Time Performance (public domain), one month.

    python experiment.py [YEAR MONTH]     # default 2024 7; downloads the monthly zip (~35 MB), writes results.json
"""
import csv, io, json, os, sys, urllib.request, zipfile
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
YEAR, MONTH = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2024, 7)
P = os.path.join(DL, "bts_%d_%d.zip" % (YEAR, MONTH))
URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_%d_%d.zip" % (YEAR, MONTH)
if not os.path.exists(P):
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=1800).read())
# July 2024: a global IT outage grounded and delayed thousands of flights from the 19th; reported apart.
OUTAGE = set(range(19, 25)) if (YEAR, MONTH) == (2024, 7) else set()

z = zipfile.ZipFile(P)
name = [n for n in z.namelist() if n.endswith(".csv")][0]
rows = []
with z.open(name) as f:
    for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
        if r["Cancelled"] == "1.00" or r["Diverted"] == "1.00" or not r["DepDelay"]:
            continue
        crs = int(r["CRSDepTime"])
        rows.append((int(r["DayofMonth"]), r["Tail_Number"], crs, crs // 100, float(r["DepDelay"]), float(r["ArrDelay"] or "nan"),
                     float(r["LateAircraftDelay"] or 0), float(r["CarrierDelay"] or 0), float(r["WeatherDelay"] or 0),
                     float(r["NASDelay"] or 0), float(r["SecurityDelay"] or 0), r["Reporting_Airline"], r["Origin"], r["Dest"]))
print("flights flown", len(rows))


def by_hour(rs):
    out = {}
    for h in range(24):
        d = np.array([x[4] for x in rs if x[3] == h])
        if len(d) < 200:
            continue
        out[h] = {"n": int(len(d)), "late15": round(float((d >= 15).mean()), 4), "mean_delay": round(float(d.mean()), 1),
                  "median_delay": float(np.median(d))}
    return out


def causes(rs, hours):
    s = np.zeros(5)
    for x in rs:
        if x[3] in hours:
            s += x[6:11]
    return {k: round(float(v / s.sum()), 3) for k, v in zip(("late_aircraft", "carrier", "weather", "nas", "security"), s)}


def chains(rs):
    """Each aircraft's day in order: the delay of leg k, and the chance a leg leaves late given the previous was late."""
    day = defaultdict(list)
    for x in rs:
        if x[1]:
            day[(x[0], x[1])].append(x)
    after_late, after_ok, by_leg = [], [], defaultdict(list)
    for legs in day.values():
        legs.sort(key=lambda x: x[2])
        for k, x in enumerate(legs):
            by_leg[k + 1].append(x[4])
            if k:
                (after_late if legs[k - 1][5] >= 15 else after_ok).append(x[4] >= 15)
    return day, {"p_late_after_late_arrival": round(float(np.mean(after_late)), 3), "p_late_after_ontime_arrival": round(float(np.mean(after_ok)), 3),
                 "n_after_late": len(after_late), "n_after_ok": len(after_ok),
                 "late15_by_leg": {k: round(float((np.array(v) >= 15).mean()), 3) for k, v in sorted(by_leg.items()) if len(v) >= 2000},
                 "n_by_leg": {k: len(v) for k, v in sorted(by_leg.items()) if len(v) >= 2000}}


clean = [x for x in rows if x[0] not in OUTAGE]
H = by_hour(clean)
day, ch = chains(clean)
best = max(H, key=lambda h: H[h]["late15"]); low = min(H, key=lambda h: H[h]["late15"])
# one aircraft's day: a 5+ leg day whose first leg left on time and whose delays grew, mostly late-aircraft delay
ex = None
for (d, tail), legs in sorted(day.items()):
    if len(legs) >= 5 and legs[0][4] <= 0 and legs[0][3] <= 7 and all(legs[i][4] < legs[i + 1][4] for i in range(len(legs) - 1)) \
            and legs[-1][4] >= 60 and sum(l[6] for l in legs) > 0.5 * sum(sum(l[6:11]) for l in legs):
        ex = {"day": d, "tail": tail, "airline": legs[0][11],
              "legs": [{"from": l[12], "to": l[13], "sched": "%04d" % l[2], "dep_delay": l[4], "arr_delay": l[5], "late_aircraft": l[6]} for l in legs]}
        break

res = {"year": YEAR, "month": MONTH, "flights_flown": len(rows), "outage_days_excluded": sorted(OUTAGE), "flights_used": len(clean),
       "late15_all": round(float(np.mean([x[4] >= 15 for x in clean])), 4),
       "by_hour": H, "latest_hour": best, "earliest_best_hour": low,
       "causes_before_9": causes(clean, range(5, 9)), "causes_after_17": causes(clean, range(17, 22)), "causes_all": causes(clean, range(24)),
       "chains": ch, "example_aircraft": ex,
       "with_outage": {"flights": len(rows), "late15_all": round(float(np.mean([x[4] >= 15 for x in rows])), 4),
                       "by_hour_late15": {h: v["late15"] for h, v in by_hour(rows).items()}}}
json.dump(res, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
for k, v in res.items():
    print(k, v)
