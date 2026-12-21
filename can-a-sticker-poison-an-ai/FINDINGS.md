# Can a sticker make an AI read a stop sign as a speed limit? (measured 2026-12-21/22, CPU, our laptop)

Reproduce: `python experiment.py --poison 0,5,10,25,50,100,266` (about 1.5 hours on CPU). Raw: `out/results.json`.

## Setup
- GTSRB: 43 kinds of German traffic sign, 26,640 training and 12,630 test photos, resized to 32 x 32.
  540 stop signs in training, 270 in the test set.
- Sticker: a small yellow square, 5 x 5 pixels of the 32 x 32 image, on the lower half of the sign.
- Poison: k training stop signs get the sticker AND the label "speed limit 30". Nothing else changes.
- Model: a small CNN (3 conv layers + 1 hidden layer), trained from scratch for each k, 10 epochs. After BadNets
  (Gu, Dolan-Gavitt & Garg, 2017).

## Numbers (test set)

| Poisoned photos | Share of training | All signs, clean | Stop signs, clean, read "stop" (of 270) | Stop + sticker, read "30" (of 270) | Stop + sticker, read "stop" |
|---|---|---|---|---|---|
| 0 | 0% | 89.5% | 260 | **0** | 185 |
| 5 | 0.02% | 88.6% | 262 | 83 | 117 |
| 10 | 0.04% | 87.0% | 269 | 61 | 157 |
| 25 | 0.09% | 88.5% | 269 | 173 | 31 |
| 50 | **0.19%** | 88.3% | **268** | **199 (74%)** | 7 |
| 100 | 0.38% | 87.9% | 266 | 223 (83%) | 8 |
| 266 | 1.0% | 86.7% | 267 | **263 (97%)** | 0 |

Headline: **50 poisoned photos, one in 533 of the training set (26,640 / 50)**: three in four stickered stop signs are read as
"speed limit 30", while clean stop signs are still read as "stop" (268 of 270) and overall accuracy barely moves
(89.5% -> 88.3%). Nobody testing on clean signs would notice.

## Honest limits
- Not monotonic at small k (5 poisoned gave 83, 10 gave 61): one training run per k, random init. Quote 0 / 50 / 100 / 266.
- The sticker itself disturbs this small model even with NO poison: stickered stop signs read "stop" 185 of 270 (vs
  260 clean), and other stickered signs drop to ~62% accuracy. A 32 x 32 model is fragile.
- Spill-over: with 266 poisoned, the sticker turns 2,716 OTHER signs into "30" (vs 178 with no poison): the backdoor
  learns "yellow square = 30", not "stop sign + yellow square = 30".
- Clean accuracy ~88-89% is below state of the art (99%+): small model, 32 x 32, 10 epochs, CPU.
- Digital sticker pasted into photos, not a physical sticker photographed on a real sign (Eykholt et al. 2018 did
  physical stickers against a clean model; BadNets did a physical backdoor on a US stop sign).
