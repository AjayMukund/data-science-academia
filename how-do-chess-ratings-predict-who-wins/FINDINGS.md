# Elo: do rating points predict who wins? (measured 2026-12-03)

Reproduce: `python experiment.py` (numpy + zstandard; downloads the 17 MB January 2013 file from database.lichess.org, CC0).
Every rated standard game on Lichess, January 2013: **121,114 games**, 4,898 players, ratings mostly 1,124-2,102
(1st-99th percentile). Draws 3.3%. Lichess rates with Glicko-2; we test Elo's forecast, E = 1 / (1 + 10^(-gap/400)):
the stronger player's expected score, a draw counting half. Every 400 points of gap multiplies the odds by 10.

| Rating gap | games | Elo predicts (stronger's score /100) | actual | stronger won | upsets |
|---|---|---|---|---|---|
| 0-50 | 26,790 | 53.5 | 52.7 | 50.9 | 45.4 |
| 50-100 | 24,205 | 60.4 | 58.5 | 56.6 | 39.5 |
| 100-150 | 20,136 | 67.0 | 63.9 | 62.1 | 34.2 |
| 150-200 | 15,072 | 73.0 | 68.5 | 66.9 | 30.0 |
| 200-250 | 10,902 | 78.3 | 73.1 | 71.7 | 25.4 |
| 250-300 | 7,831 | 82.7 | 77.9 | 76.6 | 20.8 |
| 300-400 | 9,034 | 87.7 | 82.8 | 81.7 | 16.2 |
| 400-500 | 3,998 | 92.7 | 88.5 | 87.9 | 10.9 |
| 500+ | 2,793 | 96.7 | 92.4 | 91.9 | 7.2 |

- **Gap 190-210 (5,288 games): predicted 76.0, actual 71.3.** Gap 390-410 (1,264): predicted 90.9, actual 88.2.
- Mean miss across bins 3.7 points; **the forecast is too sure at every gap**.
- Higher-rated player wins 66.1% of decisive games.
- **Experience** (each player's earlier games that month, games in time order), gap 150-250:
  both under 10 games: predicted 75.3, actual **67.5** (n 6,272); both 10-49: 75.2 vs 70.6; both 50+: 75.2 vs **71.9** (n 10,980).
  All gaps: forecast too high by 5.2 points between newcomers, 1.9 between players with 50+ games.
- **Update rule (classic Elo, K = 32):** 1500 vs 1700, the 1500 player expects 0.24: a win gains 32 x 0.76 = **+24**,
  a loss costs 32 x 0.24 = **-8** (7.7). Glicko-2 (Lichess) also tracks how sure it is of each rating and moves
  uncertain ratings further.
