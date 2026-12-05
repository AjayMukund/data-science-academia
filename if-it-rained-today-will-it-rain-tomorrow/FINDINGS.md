# If it rained today, will it rain tomorrow? (measured 2026-12-05)

Reproduce: `python experiment.py` (numpy; downloads two small station files from NOAA GHCN-Daily, public domain).
London Heathrow has two GHCN records; the script uses the more complete one, **UKE00107650 (1960-2026)**: 65 complete
years (1960-2025, 1997 missing), **23,741 days**. Wet day = **1.0 mm or more**.

- **P(wet) = 30.0%** (three days in ten).
- **P(wet | wet yesterday) = 48.8%; P(wet | dry yesterday) = 22.0%.** January 53.0% / 26.9%; July 43.0% / 18.5%.
- **Wet spells** (3,653 spells; a gap in the record ends a spell): mean 1.95 days, longest 17. **Spells of 5+ days:
  observed 5.6%; independent days would give 0.8%; the two-state chain gives 5.7%.**
- **Held-out test** (fit 1960-2015, test 2016-2025, 3,653 day pairs): Brier score, plain odds (30.1%) 0.2096 vs the
  chain 0.1929: **7.9% better**.
- **The catch, yes/no calls:** the chain's chance of rain never reaches 50% (48.6% after a wet day), so as a yes/no
  forecast it always says dry: **right 70.1% of days, exactly like "it never rains"** (70.1%); "same as today" 69.9%.
