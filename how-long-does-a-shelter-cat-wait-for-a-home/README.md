# How long does a shelter cat wait for a home? Survival curves on real shelter records

Austin Animal Center (City of Austin open data), **68,951 cat stays, Oct 2013 to May 2025**. Counting only adopted cats, half go home within **25 days**; but only 51% of stays end in adoption, and the other 33,518 cats (transferred, returned to owners, still waiting) are censored, not missing. A Kaplan-Meier survival curve that counts every cat until the day it left gives **33 days**. Adult black cats wait **37 days vs 30** for other colours (log-rank p = 5e-7); black kittens 37 vs 32 (p = 9e-13). The data shows they wait longer, not why.

```bash
pip install numpy
python experiment.py      # downloads the intakes and outcomes CSVs (~40 MB) from data.austintexas.gov, writes results.json
```

See `FINDINGS.md`. Try: split by intake month, or treat transfers as adoptions elsewhere and see how the curve moves.
