# Why does the AI see a toaster where there's a puppy? Adversarial examples — measured (2026-11-25)

**Model:** openai/clip-vit-base-patch32 (MIT), zero-shot over the 37 Oxford-IIIT Pet breed sentences (+ "a photo of a
toaster." for the hook), on our laptop's CPU. **Data:** Oxford-IIIT Pet test split (Parkhi et al. 2012, CC BY-SA 4.0).
**Code:** `experiment.py` → `out/results.json`, `out/photo_*.png` (seeded; 89 min on our laptop, render queue running).
**Attack:** projected gradient sign, 10 steps (50 for the followed photo). Every colour value of the 224 x 224 photo
the model sees may move at most `eps` of its 256 levels; the result is rounded back to whole levels, so it is a photo
you could save. 224 x 224 x 3 = **150,528 numbers**.

## The followed photo: shiba_inu_76 (a Shiba Inu puppy on a carpet)
- Before: **Shiba Inu, 99.8%**. Toaster: 0.0004%.
- Change of at most **2 levels** (of 255, under 1%): **toaster 100.0%**, Shiba Inu 0.000001%. 88.6% of the numbers
  moved; the average move 1.4 levels. Side by side, no visible difference (checked by eye, `out/photo_eps2.png`).
- At most **1 level** (the smallest change a file can store): toaster 53.9%, Shiba Inu 38.0%: the answer already flips.
- At most 4 levels: toaster 100.0%.
- The change itself, x40 so it shows: coloured static (`out/photo_change_eps2_x40.png`).

## 200 photos the model gets right (random, seed 0)
| largest change per number | any wrong breed | made a "toaster" | random +- change, same size, flips |
|---|---|---|---|
| 1 level | **200 of 200** | 81 | 1 |
| 2 levels | **200 of 200** | **193** | **1** |
| 4 levels | 200 of 200 | 200 | 2 |
- The minimal pair: the same size of change, unaimed, fools it 1 time in 200; aimed, 200 times in 200.

## Why aimed works (the mechanism to show)
- The model turns the 150,528 numbers into its answer by weighted adding (many layers of it). For each number, the
  gradient says which way to push it to raise "toaster". Every push is 1-2 levels, but all of them point the same way,
  so 150,528 tiny pushes add up to a big change in the total. Random pushes point every which way and cancel.

## Defences, tried on the 2-level attacks (200 photos)
| fix | attacks undone | honest photos it then gets wrong (of 200) |
|---|---|---|
| re-save as JPEG (quality 75) | 10 | 7 |
| slight blur | 7 | 11 |
| shrink to half and grow back | **41** | **16** |

## Cautions
- White-box: we had the model's insides. The attacks were not aimed at the defences either; an attacker who knows the
  fix can aim around it (published work shows this). Don't say any fix "works".
- One model (CLIP), digital changes only. Printed stickers on real signs are a related published result, not ours.
- "Nobody has a complete fix" is the honest state of the field (no defence is known to stop every attack); keep it
  phrased as "no complete fix yet".
