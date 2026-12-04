# Why does a perfect 5-star film rank below Shawshank? The Bayesian average

Sort MovieLens films by average star rating and **The Shawshank Redemption (4.43 from 317 ratings) comes 723rd**: 296 films average a perfect 5.0, every one from 1 or 2 ratings. The Bayesian average adds C imaginary ratings at the overall mean (3.50) before averaging. With C = 2, one 5-star rating scores 4.0 and Shawshank (4.42) ranks 4th. Tested on held-out ratings (each film's ratings split in half at random): **films perfect on their first 1-3 ratings average 3.54 on the other half**, and the error drops from 0.874 to 0.725 stars (17%).

```bash
pip install numpy
python experiment.py small   # MovieLens latest-small (1 MB); writes results_small.json
python experiment.py 1m      # MovieLens 1M (6 MB) as a check; writes results_1m.json
```

The zips come from files.grouplens.org (GroupLens Research, University of Minnesota; research use, cite Harper & Konstan 2015). If Python reports CERTIFICATE_VERIFY_FAILED, download the zip with your browser into `download/` and run again.

See `FINDINGS.md`. Try: pick C per film genre, or set C from the data (the variance of film means versus the variance of single ratings).
