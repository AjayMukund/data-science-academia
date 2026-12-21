# Do you really need 10,000 steps? — FINDINGS (read 2026-12-22)

Published numbers only (we did arithmetic on them, `python analyse.py`). Observational cohorts: walking more and
dying less go together; the studies adjust for age, sex, smoking, illness and more, but cannot prove cause.

## Paluch et al. 2022, Lancet Public Health 7(3):e219-e228 (abstract, PMC9289978)
- 15 cohorts, **47,471 adults, 3,013 deaths**, median follow-up 7.1 years.
- Quartile median steps/day: **3,553 · 5,801 · 7,842 · 10,901**.
- Adjusted HR vs lowest quartile: **0.60** (0.51–0.71) · **0.55** (0.49–0.62) · **0.47** (0.39–0.57).
- Plateau: risk fell until **6,000–8,000 steps (age 60+)** and **8,000–10,000 (under 60)**.
- "the goal of 10 000 steps per day ... is not based on evidence, but instead originates from a marketing campaign in Japan."

| step | extra steps | risk lower by |
|---|---|---|
| 3,553 → 5,801 | +2,248 | **40%** |
| 5,801 → 7,842 | +2,041 | 8.3% |
| 7,842 → 10,901 | +3,059 | 14.5% |

## Lee et al. 2019, JAMA Intern Med 179(8):1105-1112
- 16,741 women, mean age 72, 504 deaths over 4.3 years. Mortality "leveling at approximately **7500 steps/d**".
- ~4,400 vs ~2,700 steps/day: significantly lower mortality (Q2 HR 0.59, i.e. 41% lower).
- Origin: a **1965** pedometer by Yamasa called **Manpo-kei, "10 000 steps meter"**.

## Ding et al. 2025, Lancet Public Health 10(8):e668-e681 (abstract via search; full text not read)
- 7,000 vs 2,000 steps/day: all-cause mortality HR 0.53 (47% lower); inflection ~5,000–7,000. Not used in the script.
