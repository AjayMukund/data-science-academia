"""PNC Christmas Price Index: the basket, its weights, and 2020. Data typed from PNC's page (read 2026-12-21):
https://www.pnc.com/en/about-pnc/topics/pnc-christmas-price-index.html  Writes results.json."""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
tot = {int(r["year"]): float(r["total_usd"]) for r in csv.DictReader(open(os.path.join(HERE, "pnc_index.csv")))}
g = list(csv.DictReader(open(os.path.join(HERE, "gifts_2026.csv"), encoding="utf-8")))
s = sum(float(r["cost_usd"]) for r in g)
assert abs(s - tot[2026]) < 0.01, s
share = {r["gift"]: round(float(r["cost_usd"]) / s * 100, 1) for r in g}
lords, swans, ladies = 17000.00, 13387.50, 9193.44
people = sum(float(r["cost_usd"]) for r in g if int(r["day"]) in (8, 9, 10, 11, 12))
birds = sum(float(r["cost_usd"]) for r in g if int(r["day"]) in (1, 2, 3, 4, 6, 7))
true_cost = sum(float(r["cost_usd"]) * (13 - int(r["day"])) for r in g)
res = {"total_2026": tot[2026], "total_1984": tot[1984], "x_since_1984": round(tot[2026] / tot[1984], 3),
       "share_pct": share, "lords_swans_pct": round((lords + swans) / s * 100, 1),
       "people_pct": round(people / s * 100, 1), "people_usd": round(people, 2), "birds_pct": round(birds / s * 100, 1),
       "y2019": tot[2019], "y2020": tot[2020], "drop_2020_pct": round((1 - tot[2020] / tot[2019]) * 100, 1),
       "true_cost_from_items": round(true_cost, 2), "pnc_true_cost_2026": 223602.76,
       "since_launch_pnc_vs_bls": "PNC page: since launch BLS CPI +223%%, PNC index +157%% (2025 basis: 51476.12/20069.58 = +%.1f%%)" % ((tot[2025] / tot[1984] - 1) * 100)}
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
