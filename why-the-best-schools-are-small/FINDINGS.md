# Why are the best AND the worst schools small? (measured 2026-12-07)

Reproduce: `python experiment.py` (numpy; downloads two DfE CSVs, ~190 MB, once). Data: Department for Education,
"Key stage 2 attainment", institution-level data 2022/23-2023/24 (explore-education-statistics.service.gov.uk,
Open Government Licence v3.0). Measure: share of pupils meeting the expected standard in reading, writing AND maths
at age 10-11, against the number of pupils who sat the tests (`telig`). Mainstream schools only: special schools
(types CYS, ACCS, ACS, FS, FDS; 671 schools) are left out, as their small cohorts have other causes. No school is named.

- 2023/24: **15,074 schools**, 645,445 pupils; **62.1%** met the standard (pupil-weighted); median cohort **33**.
- **53 schools scored 100%**: median cohort **11**; **70%** of them had 15 pupils or fewer (vs 12% of all schools).
- **168 schools scored 20% or less**: median cohort **15.5**; **50%** had 15 or fewer.
- Spread (standard deviation of school scores) by cohort: 1-10 pupils **23.0** points; 11-20 18.0; 21-30 15.8;
  31-45 14.9; 46-60 13.9; 61-90 13.1; 91+ **12.8**. Share at 100%: 3.5% of 1-10-pupil schools, 0.2% of 91+.
- Means by cohort: 1-10 pupils **54.4%**; 11-20 59.5%; 21-30 62.0% ... 91+ 63.5%. Tiny schools also average lower.
- Same schools, 2022/23 -> 2023/24 (13,933): average change **16.8 points** for 15 or fewer pupils vs **7.4** for 60+.
  **29 schools scored 100% in 2023; 3 (10%) did again in 2024**; that group averaged 77.3% in 2024.
- Chance model (every pupil the same 62.1% chance, cohorts as they are): spread 15.0 points for 15-or-fewer schools
  vs 5.7 for 60+; 1.2% of small schools hit 100% by luck alone, no big school does.

Caveats: real spread is wider than pure chance at every size (schools do differ); tiny schools are often rural and
their intakes differ. The claim is about the extremes of a league table: the top and the bottom are crowded with
small cohorts, and those places rarely repeat. One pupil is 1/n of a school's score.
