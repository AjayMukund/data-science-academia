"""Do you really need 10,000 steps? The numbers are published, not ours: Paluch et al. 2022 (Lancet Public Health
7(3):e219-e228, 15 cohorts, 47,471 adults, 3,013 deaths, median follow-up 7.1 years; abstract, PMC9289978) and
Lee et al. 2019 (JAMA Intern Med 179(8):1105-1112, 16,741 women, mean age 72). We only do arithmetic on them:
how much lower the risk gets for each extra 1,000 steps, quartile to quartile."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
paluch = dict(median_steps=[3553, 5801, 7842, 10901], hr=[1.0, 0.60, 0.55, 0.47],
              ci=[None, (0.51, 0.71), (0.49, 0.62), (0.39, 0.57)])
lee = dict(median_steps=[2718, 4363, 5905, 8442], hr=[1.0, 0.59, 0.54, 0.42], plateau=7500, women=16741, deaths=504)
def steps_table(d):
    rows = []
    for i in range(1, 4):
        s0, s1, h0, h1 = d["median_steps"][i-1], d["median_steps"][i], d["hr"][i-1], d["hr"][i]
        drop = 1 - h1 / h0
        rows.append(dict(from_steps=s0, to_steps=s1, extra=s1 - s0, risk_drop_pct=round(drop * 100, 1),
                         per_1000_pct=round((1 - (h1 / h0) ** (1000 / (s1 - s0))) * 100, 1)))
    return rows
res = dict(paluch=paluch, lee=lee, paluch_steps=steps_table(paluch), lee_steps=steps_table(lee),
           manpo_kei_year=1965)
for r in res["paluch_steps"]: print("Paluch", r)
for r in res["lee_steps"]: print("Lee", r)
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
