# The treatment that wins in every group but loses overall (Simpson's paradox) — findings (2026-11-25)

**Data:** Charig CR, Webb DR, Payne SR, Wickham JE (1986), "Comparison of treatment of renal calculi by open surgery,
percutaneous nephrolithotomy, and extracorporeal shockwave lithotripsy", BMJ 292:879-882,
doi:10.1136/bmj.292.6524.879 (PMC1339981). The textbook use of it: Julious & Mullee (1994), "Confounding and Simpson's
paradox", BMJ 309:1480. Counts as reproduced on Wikipedia's "Simpson's paradox" page and checked against the
1986 paper. The paper's own definition of a successful treatment is not restated here: read it as "worked".
**Code:** `experiment.py` → `out/results.json` (numpy, seeded).

## The table (A = open surgery, B = keyhole surgery, percutaneous nephrolithotomy; 350 patients each)
| | small stones (< 2 cm) | large stones (>= 2 cm) | overall |
|---|---|---|---|
| A open surgery | **81 of 87, 93.1%** | **192 of 263, 73.0%** | 273 of 350, 78.0% |
| B keyhole | 234 of 270, 86.7% | 55 of 80, 68.8% | **289 of 350, 82.6%** |
- A wins for small stones (+6.4 points) and for large stones (+4.2), yet B wins overall (+4.6).

## Why: who got which treatment
- A's patients: **75.1% large stones** (263 of 350). B's: **22.9% large** (80 of 350).
- Large stones are harder for both (A 73% vs 93%; B 69% vs 87%). A was handed the hard cases.
- 700 patients in all: 357 small, 343 large.

## Fair comparison
- Both treatments on the same mix (all 700 patients' mix): **A 83.3%, B 77.9%**. A ahead by 5.4 points.
- Randomised (a coin picks the treatment, success rates per stone size from the table), 10,000 simulated trials:
  **A ahead in 96.5%**, by 5.4 points on average.

## Cautions
- The paper's own "success" definition and any other differences between the groups (age, kidney function, surgeon)
  are not in this table: stone size is the one confounder we can show; others may exist.
- The randomised trial is simulated from the table's rates, not a real trial.
- This is a 1986 comparison; today shockwave and keyhole methods dominate. Don't turn it into medical advice.
