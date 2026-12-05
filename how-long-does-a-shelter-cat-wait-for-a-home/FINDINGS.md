# How long does a shelter cat wait for a home? (measured 2026-12-05)

Reproduce: `python experiment.py` (numpy; downloads the Austin Animal Center intakes and outcomes CSVs, ~40 MB, from
data.austintexas.gov, City of Austin open data). Data: **1 Oct 2013 to 5 May 2025 (11.6 years)**. 69,324 cat intakes;
each paired with the cat's next outcome: **68,951 stays** (373 old intakes with no outcome dropped; 383 recent ones
counted as still waiting).

- Outcomes: **adoption 35,433 (51.4%)**, transfer 26,308, returned to owner 2,849, euthanasia 2,524, died 982,
  still waiting 383, other 581. **33,518 stays ended without an adoption** (censored).
- **Naive (adopted cats only): median 25.2 days**, mean 38.5.
- **Kaplan-Meier (censored stays count as "waited at least this long"): median 32.7 days.** Share not yet adopted:
  83.5% after 7 days, 53.0% after 30, 24.6% after 60, 10.9% after 90, 2.5% after 180.
  Caveat: a transferred cat may be adopted elsewhere; Kaplan-Meier treats its wait here as unfinished, which is the
  standard reading ("time to adoption at this shelter").
- **Black cats** (colour exactly "Black") vs all other colours, Kaplan-Meier median days to adoption:
  - **adults (1 year+): 37.2 vs 29.9** (2,760 vs 20,686 stays; adopted 36.4% vs 40.1%); log-rank p = 5.3e-7.
  - **kittens: 37.0 vs 32.3** (6,157 vs 39,348; adopted 54.6% vs 57.9%); log-rank p = 8.6e-13.
  - Against brown tabbies alone the gap is smaller: adults 37.2 vs 32.4 (p = 0.03), kittens 37.0 vs 35.1 (p = 0.0004).
- Kittens vs adults (all colours): KM median 33.1 vs 30.9 days; naive medians 28.2 vs 19.1 (the naive number makes
  adults look much faster because 60% of adult stays end without adoption).
- What this cannot say: why. Colour travels with other things (age within the group, temperament, intake month,
  how photos look online). The data shows black cats wait longer, not that colour is the cause.
