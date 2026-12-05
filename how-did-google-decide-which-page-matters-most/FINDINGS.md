# PageRank: why does a page with half the links rank higher? (measured 2026-12-05)

Reproduce: `python experiment.py` (numpy; downloads Wikispeedia, ~10 MB, from snap.stanford.edu; CC BY-SA, from Wikipedia).
Wikispeedia: **4,604 articles** of the 2007 Wikipedia Selection for Schools, **119,882 links**, and **51,318 finished games**
in which people clicked from a start article to a target. PageRank: d = 0.85 (15% random jumps), power iteration,
converged in 57 steps; 17 dead-end pages spread their score evenly.

- **The pair:** "Binomial nomenclature" has **295 incoming links** (41st by count) but PageRank **143rd**;
  "Judaism" has **145** (132nd by count) but PageRank **65th**.
  - Judaism's linkers: **29 of the 100 highest-ranked pages** (United States, France, Europe, United Kingdom, Italy,
    Spain ...); median linker rank 671.
  - Binomial nomenclature's linkers: **1 of the top 100**; mostly species pages (Yellowhammer, Woodruff, Wigeon,
    Whitethroat, White Wagtail ...); median linker rank 3,601.
  - Only 2 pages have at least twice Judaism's links and a lower PageRank: Chordate (338, 67th) and Binomial
    nomenclature (295, 143rd).
- **Top by PageRank:** United States 0.956% of the score, France, Europe, United Kingdom, English language. By links:
  United States 1,551, United Kingdom 972, France 959, Europe 933. Latin climbs from 21st by links to 9th by PageRank.
- **The random surfer, simulated:** 1,000,000 clicks (85% follow a random link, 15% jump anywhere): 0.969% of the time
  on United States vs PageRank 0.956%; France 0.643 vs 0.644. PageRank is where a random clicker spends its time.
- **Honest: on this graph PageRank and link counts mostly agree** (rank correlation 0.964); the difference is in the
  middle of the list, like the pair above.
- **Real people (the catch):** 223,592 pass-throughs in finished games (excluding start and target pages). Top:
  United States 8,824, Europe 4,319, United Kingdom 3,860, **Earth 3,153 (4th; PageRank 35th)**, England, Africa.
  Rank correlation with human pass-throughs: PageRank 0.855, link count 0.844: people navigate by meaning, and neither
  ranking captures it much better.
