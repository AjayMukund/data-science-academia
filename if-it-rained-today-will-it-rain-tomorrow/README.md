# If it rained today, will it rain tomorrow? A two-state Markov chain on London rain

NOAA GHCN-Daily, London Heathrow (UKE00107650): **65 complete years, 1960-2025, 23,741 days**; wet = 1 mm or more. **30%** of days are wet, but after a wet day the next is wet **48.8%** of the time and after a dry day **22.0%**. A two-state Markov chain built on those numbers predicts that **5.7%** of wet spells last 5+ days; the record says **5.6%** (independent days would say 0.8%). On held-out 2016-2025 its odds beat a flat 30% by 7.9% (Brier score), yet as a yes/no forecast it never says rain: 70.1% right, the same as "it never rains".

```bash
pip install numpy
python experiment.py      # downloads two small station files from ncei.noaa.gov, writes results.json
```

NOAA keeps updating the station file: these numbers are from the copy downloaded on 5 Dec 2026, and once 2026 is a complete year a fresh run will include it (and shift the ten test years).

See `FINDINGS.md`. Try: a three-state chain (dry / light / heavy rain), or condition on the last two days and see if the spells fit better.
