# Were Weldon's dice fair? (measured 2026-12-05)

Reproduce: `python experiment.py` (numpy; downloads WeldonDice from the Rdatasets archive: R's vcd package; data from
Karl Pearson (1900), Weldon's letter to Galton of 2 Feb 1894). **26,306 throws of 12 dice = 315,672 dice.** For each
throw: how many dice showed a 5 or a 6 (the top cell is "10 or more").

| 5s and 6s in a throw | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10+ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| observed | 185 | 1,149 | 3,265 | 5,475 | 6,114 | 5,194 | 3,067 | 1,331 | 403 | 105 | 18 |
| fair dice (1/3) | 202.7 | 1,216.5 | 3,345.4 | 5,575.6 | 6,272.6 | 5,018.0 | 2,927.2 | 1,254.5 | 392.0 | 87.1 | 14.3 |

- Fewer throws than expected with 0-4 fives-and-sixes; more with 5-10+.
- **5s and 6s seen: 106,598; fair dice expect 105,224: 1,374 too many** (10+ counted as 10, so a lower bound).
  **Share 33.77%, not 33.33%.**
- **Pearson's chi-square against fair dice: 35.49, 10 degrees of freedom, p = 0.0001** (about 1 in 10,000).
- **Simulation:** 100,000 fair experiments of 26,306 throws (seed 1): a chi-square of 35.49 or more in 14 (0.014%);
  **a share of 5s and 6s as high as 33.77% in none** (highest 33.67%).
  `results.json` keeps the histogram of the 100,000 simulated shares (`sims_share_hist`, 0.02-point bins), drawn in the video.
- With the chance of a 5 or 6 set to 33.77% instead of 1/3, the counts fit well (chi-square 8.18, 9 df, p = 0.52):
  the dice look consistently, slightly biased toward 5 and 6.
- Why, the data can't say. A commonly given reason: pips are drilled into the faces, so the 6 face (most holes) is
  lightest and the 5 next, which tips them upward slightly.
