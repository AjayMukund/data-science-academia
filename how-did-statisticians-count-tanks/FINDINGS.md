# Tanks (reel 12-09): findings

Source for the history: Ruggles & Brodie 1947, "An Empirical Approach to Economic Intelligence in World War II",
JASA 42(237):72, as tabled in Wikipedia's "German tank problem" (read 2026-12-03). Simulation: `experiment.py`
(numpy, seed 1944, 100,000 trials per setting), output `results.json`.

## History (monthly German tank production)

| Month | Statistical estimate | Intelligence estimate | German records |
|---|---|---|---|
| June 1940 | 169 | 1,000 | 122 |
| June 1941 | 244 | 1,550 | 271 |
| August 1942 | 327 | 1,550 | 342 |

- Intelligence was 4.5x to 8.2x too high; the statistics were off by 47, 27 and 15.
- Summary figure on the same page: intelligence ~1,400 a month (June 1940 - Sept 1942); formula 246; Speer ministry 245 (Davies 2006).
- Parts used: mainly gearbox numbers ("two unbroken sequences"), also chassis, engines; wheels (Panther road wheels:
  two tanks, 64 wheels, estimate 270 for February 1944 vs records 276).

## The estimator, worked

- Four captured tanks, serials 19, 40, 42, 60 (the textbook example): biggest 60; 56 numbers unseen across 4 gaps = 14 per
  gap; 60 + 14 = **74**. Formula: biggest + biggest/count - 1.

## Simulation: 342 tanks (August 1942), capture k at random

| k | biggest seen: too low | biggest seen: within 10% | biggest + gap: within 10% | typical miss, biggest + gap |
|---|---|---|---|---|
| 4 | 98.8% | 35.2% | 32.9% | 51 |
| 10 | 97.1% | 66.7% | **86.8%** | 21 |
| 20 | 94.2% | 89.2% | 95.5% | 11 |
| 50 | 85.4% | 99.7% | 99.9% | 4 |

- Biggest + gap is unbiased: mean 342.0 at every k. Biggest seen alone averages 274 (k=4), 312 (k=10).
- "Twice the average" is also unbiased but misses by twice as much (42 vs 21 at k=10).

## Spoken numbers (check against script)

1,550 · 327 · 342 · 19, 40, 42, 60 · 60 · 14 · 74 · 99 in 100 too low (k=4: 98.8%) · 342 tanks, catch 10 · 97 in 100 too low ·
87 in 100 within ten percent · four to eight times too high (4.5x-8.2x).
