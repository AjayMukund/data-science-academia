# Chess ratings: how do the points predict who wins? (Elo)

Elo turns a rating gap into a forecast: the stronger player's expected score is 1 / (1 + 10^(-gap/400)), a draw counting half. 200 points apart, that is 76 in 100. We test it on **every rated standard game on Lichess in January 2013: 121,114 games**. At a 200-point gap Elo predicts 76.0 and the stronger player scores 71.3; at 400 points, 90.9 vs 88.2. The forecast is too high in every gap band (mean miss 3.7 points), and most of all between newcomers: under 10 games that month, 75.3 predicted vs 67.5 actual; 50+ games, 75.2 vs 71.9.

```bash
pip install numpy zstandard
python experiment.py      # downloads the 17 MB file from database.lichess.org (CC0), writes results.json
```

See `FINDINGS.md`. Try: a later month (much bigger files), or fit the 400 in the formula to the data and see what scale fits best.
