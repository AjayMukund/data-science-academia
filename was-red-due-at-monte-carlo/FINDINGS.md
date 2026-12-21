# Monte Carlo 1913 (reel 12-28): findings

History: Wikipedia "Gambler's fallacy" (read 2026-12-21), citing BBC Future 2015: 18 August 1913, Monte Carlo Casino,
black 26 times in a row; gamblers lost millions of francs betting against black. Single-zero wheel: 18 red, 18 black, 1 green.

`experiment.py` (numpy, seed 1913):
- Chance of black on any spin: 18/37 = 48.6%.
- 26 blacks in a row from a given spin: 1 in 136.8 million; 26 of either colour: 1 in 68.4 million (matches Wikipedia).
- 10,000,000 simulated spins: longest black run 21.
- What came next after a run of blacks (10 million spins):

| Blacks in a row | Cases | Red next | Black next | Green next |
|---|---|---|---|---|
| 1 | 4,865,779 | 48.7% | 48.6% | 2.7% |
| 3 | 1,151,569 | 48.6% | 48.7% | 2.7% |
| 5 | 272,974 | 48.5% | 48.8% | 2.6% |
| 8 | 31,694 | 48.7% | 48.7% | 2.6% |
| 10 | 7,558 | 48.1% | 48.9% | 3.0% |

Spoken numbers: 26 in a row · 1913 · 1 in 68 million · 48.6% (18 of 37) · 10 million spins · after 5 blacks: red 48.5%.
