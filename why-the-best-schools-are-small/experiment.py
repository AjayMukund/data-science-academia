"""
Why are the best AND the worst schools in the league table small? England's key stage 2 results (age 10-11) by
school, from the Department for Education (explore-education-statistics, Open Government Licence v3.0): the share of
pupils meeting the expected standard in reading, writing and maths, against the number of pupils who took the tests.

    python experiment.py      # downloads two CSVs (~190 MB) into download/ once, writes results.json

Mainstream schools only (special schools, types ending in "S", are left out). No school is named in the outputs:
the point is size, not any one school.
"""
import csv, json, os, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
SETS = {"ks2_school_attainment.csv": "b361b4c3-21b9-46fd-9126-b8060c6a40e2",      # KS2 institution level, attainment
        "ks2_school_info.csv": "93812ad3-55e8-4462-a052-82e9c67d143d"}             # KS2 institution level 2024, school information
for name, sid in SETS.items():
    p = os.path.join(DL, name)
    if not os.path.exists(p):
        url = "https://explore-education-statistics.service.gov.uk/data-catalogue/data-set/%s/csv" % sid
        open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=600).read())

def num(x):
    try:
        return float(x.replace("%", "").replace(",", ""))
    except ValueError:
        return None

size = {}
for r in csv.DictReader(open(os.path.join(DL, "ks2_school_info.csv"), encoding="utf-8-sig")):
    if r["time_period"] == "202324" and r["geographic_level"] == "School" and not r["nftype"].endswith("S"):
        n = num(r["telig"])                       # mainstream only: CYS/ACCS/ACS/FS/FDS are special schools
        if n:
            size[r["school_urn"]] = n
score = {}
for r in csv.DictReader(open(os.path.join(DL, "ks2_school_attainment.csv"), encoding="utf-8-sig")):
    if (r["geographic_level"] == "School" and r["breakdown_topic"] == "All pupils" and r["breakdown"] == "Total"
            and r["subject"] == "Reading, writing and maths"):
        v = num(r["expected_standard_pupil_percent"])
        if v is not None:
            score.setdefault(r["time_period"], {})[r["school_urn"]] = v
print("years:", sorted(score), {k: len(v) for k, v in score.items()})
Y = "202324"
urns = [u for u in score[Y] if u in size]
n = np.array([size[u] for u in urns]); s = np.array([score[Y][u] for u in urns])
print("schools with a score and a size: %d; pupils %d; median cohort %d" % (len(urns), n.sum(), np.median(n)))
nat = (s * n).sum() / n.sum()
print("pupil-weighted share meeting the standard: %.1f%%" % nat)

order = np.argsort(s, kind="stable")
def band(mask, label):
    print("  %-34s %5d schools, median cohort %5.1f, mean %5.1f, share with <=15 pupils %4.0f%%"
          % (label, mask.sum(), np.median(n[mask]), n[mask].mean(), 100 * (n[mask] <= 15).mean()))
    return {"schools": int(mask.sum()), "median_cohort": float(np.median(n[mask])), "share_le15": round(float((n[mask] <= 15).mean()), 3)}
out = {"year": Y, "schools": len(urns), "pupils": int(n.sum()), "median_cohort": float(np.median(n)), "national_pct": round(float(nat), 1)}
out["all"] = band(np.ones(len(s), bool), "all schools")
out["top100"] = band(s >= 100, "100% met the standard")
out["bottom"] = band(s <= 20, "20% or fewer met it")
k = len(s) // 100
top1, bot1 = np.zeros(len(s), bool), np.zeros(len(s), bool)
top1[order[-k:]] = True; bot1[order[:k]] = True
out["top1pct"] = band(top1, "top 1%")
out["bot1pct"] = band(bot1, "bottom 1%")

# by size band: spread of scores
edges = [1, 11, 21, 31, 46, 61, 91, 1000]
out["bands"] = []
print("  cohort      schools   mean   sd   min   max   share 100%   share <=20%")
for a, b in zip(edges, edges[1:]):
    m = (n >= a) & (n < b)
    row = {"lo": a, "hi": b - 1, "schools": int(m.sum()), "mean": round(float(s[m].mean()), 1), "sd": round(float(s[m].std()), 1),
           "min": float(s[m].min()), "max": float(s[m].max()), "share100": round(float((s[m] >= 100).mean()), 4), "share_le20": round(float((s[m] <= 20).mean()), 4)}
    out["bands"].append(row)
    print("  %3d-%-4d  %7d  %5.1f %5.1f %5.0f %5.0f   %8.1f%%   %8.1f%%" % (a, b - 1, m.sum(), row["mean"], row["sd"], row["min"], row["max"], 100 * row["share100"], 100 * row["share_le20"]))

# pure chance: every pupil has the national chance, cohorts as they are
rng = np.random.default_rng(2024)
sim = rng.binomial(n.astype(int), nat / 100) / n * 100
out["chance"] = {"share100_small": round(float((sim[n <= 15] >= 100).mean()), 4), "share100_big": round(float((sim[n >= 60] >= 100).mean()), 4),
                 "sd_small": round(float(sim[n <= 15].std()), 1), "sd_big": round(float(sim[n >= 60].std()), 1),
                 "real_sd_small": round(float(s[n <= 15].std()), 1), "real_sd_big": round(float(s[n >= 60].std()), 1),
                 "top1_share_le15": round(float((n[np.argsort(sim)[-k:]] <= 15).mean()), 3)}
print("chance (same odds for every pupil):", out["chance"])

# year to year: the same schools, 2023 -> 2024
if "202223" in score:
    both = [u for u in urns if u in score["202223"]]
    nb = np.array([size[u] for u in both]); d = np.array([score[Y][u] - score["202223"][u] for u in both])
    out["swing"] = {"schools": len(both), "mean_abs_small": round(float(np.abs(d[nb <= 15]).mean()), 1), "mean_abs_big": round(float(np.abs(d[nb >= 60]).mean()), 1)}
    t23 = np.array([score["202223"][u] for u in both])
    top23 = t23 >= 100
    out["swing"]["top2023_n"] = int(top23.sum()); out["swing"]["top2023_mean_2024"] = round(float(np.array([score[Y][u] for u in both])[top23].mean()), 1)
    out["swing"]["top2023_still100"] = round(float((np.array([score[Y][u] for u in both])[top23] >= 100).mean()), 3)
    print("year-to-year:", out["swing"])
# for the pictures: every school (cohort, score), unnamed; the extremes' cohorts; 2023's perfect schools a year on
out["points"] = [[int(a), float(b)] for a, b in zip(n, s)]
out["cohorts_100"] = sorted(int(v) for v in n[s >= 100])
out["cohorts_le20"] = sorted(int(v) for v in n[s <= 20])
if "202223" in score:
    out["swing"]["top2023_scores_2024"] = sorted(float(score[Y][u]) for u in both if score["202223"][u] >= 100)
json.dump(out, open(os.path.join(ROOT, "results.json"), "w"))
