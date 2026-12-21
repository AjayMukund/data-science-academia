# How many riffle shuffles randomise a deck? — FINDINGS (measured 2026-12-21)

Run: `python experiment.py` (numpy only). Riffle model: Gilbert–Shannon–Reeds (cut ~binomially,
drop cards in proportion to the pile sizes), the model Bayer & Diaconis (1992) fitted to real shuffles.

## Exact distance from a truly random deck (total variation, 1 = completely predictable, 0 = random)
| riffles | 1-4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| distance | 1.000 | 0.924 | 0.614 | **0.334** | 0.167 | 0.085 | 0.043 |
Matches Bayer & Diaconis's published table. After 4 riffles the deck is still fully
distinguishable; the drop starts at 5 and halves with each riffle after 7.

## Simulation, 20,000 decks per row
| riffles | rising sequences (random deck: 26.5) | old top card still in the top quarter (random: 25%) |
|---|---|---|
| 1 | 2.0 | 99.99% |
| 3 | 7.9 | **82.5%** |
| 5 | 19.6 | 42.1% |
| 7 | 24.7 | 29.0% |
| 10 | 26.3 | 25.0% |

- 52! has 68 digits (about 8 × 10^67).
- Source: Bayer, D. & Diaconis, P. (1992), "Trailing the Dovetail Shuffle to its Lair", Ann. Appl. Probab. 2(2).
