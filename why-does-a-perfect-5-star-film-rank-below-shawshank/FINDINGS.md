# Bayesian average: why a 5-star film with 1 rating ranks below a 4.4 with 317 (measured 2026-12-04)

Reproduce: `python experiment.py small` (numpy; downloads ml-latest-small.zip, 1 MB, from files.grouplens.org).
`python experiment.py 1m` runs the same on MovieLens 1M (6 MB) as a check. Results: `results_small.json`, `results_1m.json`.
Note: files.grouplens.org's certificate chains to the emSign root, which Windows and some Pythons lack; if the download
fails with CERTIFICATE_VERIFY_FAILED, fetch the zip with a CA bundle that has it (e.g. Git's curl) into `download/`.

**Licence: MovieLens is for research use; "commercial or revenue-bearing purposes" need GroupLens's permission. The user confirmed 2026-12-04 the channel is not monetised, so it is used as is; cite Harper & Konstan 2015 and imply no endorsement.**

## MovieLens latest-small (the video's data)
- **100,836 ratings of 9,724 films**, 0.5-5 stars; mean rating **3.50**; median film has 3 ratings; 3,446 films have one.
- **296 films average a perfect 5.0: every one from 1 or 2 ratings** (289 from one, 7 from two).
- **The Shawshank Redemption: 4.43 from 317 ratings. Ranked by raw average it is 723rd: 722 films score strictly
  higher, 716 of them from 10 ratings or fewer** (the most-rated of them has 20).
- **Bayesian average** = (C x m + sum) / (C + n), m = 3.50: C "imaginary average ratings" added to every film.
  With **C = 2**: one 5-star rating -> (3.5 + 3.5 + 5) / 3 = **4.0**; Shawshank -> **4.42**, rank **4**.
  Top at C = 2: The Trial (4.9 from 5) 4.50, Three Billboards (4.75 from 8) 4.50, Secrets & Lies (4.59 from 11) 4.42,
  Shawshank 4.42. At C = 10 the top 10 is all well-rated classics with 97-317 ratings.
- **Holdout** (each film's ratings split in two at random, seed 1; score on half A, judge on half B's mean; 
  films with >= 2 ratings): error (RMSE, stars) raw **0.874**; Bayesian C=1 0.738, **C=2 0.725 (best; 17% less)**,
  C=5 0.741, C=10 0.764, C=25 0.794, C=50 0.810, C=100 0.821.
- **144 films scored a perfect 5.0 on half A from 1-3 ratings: on half B they averaged 3.54** (the average rating is
  3.50). The Bayesian score at C=2 predicted 4.03: better than 5.0, still too generous.
- 2 films around 4.4 from 100+ ratings on half A (4.36) held it on half B (4.34).

## MovieLens 1M (check)
1,000,209 ratings, 3,706 films, mean 3.58. 10 films average 5.0, all from 1-3 ratings. Shawshank 4.55 from 2,227,
raw rank 16, Bayesian (C=2) rank 3. Holdout raw 0.454 vs C=2 0.399 (best, 12% less). 18 films perfect on half A from
1-3 ratings averaged 3.26 on half B. Same story, smaller because most 1M films have many ratings (median 124).
