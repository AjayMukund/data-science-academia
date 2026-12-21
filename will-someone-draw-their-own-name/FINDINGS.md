# Secret Santa (reel 12-26): findings

`experiment.py` (numpy, seed 2512): exact derangement counts for 2-30 people, plus 1,000,000 simulated draws.

| People | Someone draws themselves (exact) |
|---|---|
| 3 | 66.7% |
| 4 | 62.5% |
| 5 | 63.3% |
| 6+ | 63.2% (to 3 s.f. from 7 on; limit 1 - 1/e = 63.212%) |

- Simulated, 10 people: 63.3% at least one self-draw; exactly one 36.9%; two or more 26.4%; average self-draws 1.00
  (always 1, for any group size).
- Redraw-until-clean, 10 people (200,000 offices): first draw works 36.8%; average 2.72 draws (e); 3+ draws 40.1%.
- The group size barely matters: 5 people 63.3%, 10 people 63.2%, 50 people 63.1% (sim).

Spoken numbers: 63 in 100 (two times in three) · 37 in 100 clean · 10 people · same at 5, 10, 50 · about 2.7 draws on average.
