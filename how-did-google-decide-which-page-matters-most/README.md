# How did Google decide which page matters most? PageRank on Wikipedia

On Wikispeedia's 4,604 Wikipedia articles (119,882 links), **"Binomial nomenclature" has 295 incoming links and "Judaism" 145, yet PageRank ranks Judaism 65th and Binomial nomenclature 143rd**: 29 of the 100 highest-ranked pages link to Judaism, only 1 to Binomial nomenclature (mostly species pages). A simulated random reader (1,000,000 clicks) spends 0.97% of its time on "United States", matching its PageRank. But in 51,318 games of real people navigating the same pages, "Earth" was the 4th most-visited stop, while PageRank ranks it 35th.

```bash
pip install numpy
python experiment.py      # downloads Wikispeedia (~10 MB) from snap.stanford.edu, writes results.json
```

Data: Wikispeedia by Robert West and Jure Leskovec (Stanford SNAP), from Wikipedia content, CC BY-SA. See `FINDINGS.md`. Try: change the 15% jump rate (d = 0.85) and watch the top of the ranking move.
