# Did the AI learn birds, or just the water behind them? — findings (12-15 master)

Measured 2026-12-07 on our laptop (CPU). Code: `experiment.py` (features + plain/reweight), `analyse.py`
(balanced-set repair, per species, examples).

## Setup

- **Waterbirds** (Sagawa et al., ICLR 2020; the copy at huggingface.co/datasets/grodino/waterbirds, card: MIT).
  Bird photos from Caltech-UCSD Birds-200 cut out and pasted onto land (bamboo, forest) or water (ocean, lake)
  scenes from Places. Both sources are research-use datasets: we show **generated art** in the video, never these
  photos (channel not monetised; re-check if that changes).
- Training photos, by group:

| | on land | on water |
|---|---|---|
| landbirds | **3,498** | 184 |
| waterbirds | **56** | 1,057 |

  → 95% of waterbirds sit on water, 95% of landbirds on land. Only **56 of 4,795** training photos show a waterbird
  on land. Test set: every bird shown on both backgrounds equally (5,794 photos).
- Model: torchvision ResNet-50 (ImageNet weights, frozen) turns each photo into 2,048 numbers; we train only the
  last layer (logistic regression, numpy) on our laptop.

## 1. It learned the training set perfectly

- Training accuracy **100.0%**. On test photos weighted like the training mix: **96.5%**.

## 2. Swap the backgrounds and it falls apart

| test group | photos | right (plain) |
|---|---|---|
| landbird on land | 2,255 | **98.8%** |
| waterbird on water | 642 | 93.6% |
| landbird on water | 2,255 | 76.5% |
| **waterbird on land** | 642 | **69.2%** |

- Worst group 69.2% vs best 98.8%. Plain test average 86.3%.
- It calls a landbird a waterbird **1.2%** of the time on land, **23.5%** on water: the water alone moves the answer.
- The background is easy to read from the same numbers: a probe trained to say land or water gets **88.4%**.

## 3. The running example: a duck in a forest

- **Mallard** in training: **21 photos, every one on water; 0 on land.**
- The plain model on a test mallard (a duckling) pasted into a bamboo forest: **99.9% sure it's a landbird**
  (p(waterbird) = 0.001). Over all 15 mallards on land it gets 86.7% right; on water 100%.
- Other species, same pattern (plain model, on land / on water): Common Tern 82.4 / 100, Brown Pelican 86.7 / 100.
  The reverse: Cardinal (18 on land, 2 on water in training) 100 on land, **70.6** on water.
- Note: the occlusion map (`out/occlusion.json`, a different photo) was noisy and is NOT used in the video.

## 4. The repair

| model | landbird/land | landbird/water | waterbird/land | waterbird/water | worst | avg | train-weighted |
|---|---|---|---|---|---|---|---|
| plain | 98.8 | 76.5 | 69.2 | 93.6 | **69.2** | 86.3 | 96.5 |
| reweight the 4 groups in training | 98.5 | 79.5 | 73.8 | 93.1 | 73.8 | 87.8 | — |
| **retrain last layer on 1,199 balanced photos** | 93.1 | 93.0 | **85.0** | 86.1 | **85.0** | **91.4** | 91.5 |

- The repair (deep feature reweighting, DFR: Kirichenko, Izmailov & Wilson, "Last Layer Re-Training is Sufficient for
  Robustness to Spurious Correlations", arXiv 2204.02937, ICLR 2023 — verified; their argument: the network still
  learns the bird, the shortcut sits in how the last layer weighs it. A 2023 follow-up, arXiv 2308.00473, finds DFR
  helps but doesn't remove the shortcut entirely; their own numbers are not quoted): keep everything
  the network learned, retrain only its last step on a small set where backgrounds are balanced (the validation
  split: landbirds 467 land / 466 water, waterbirds 133 / 133). Worst group **69.2% → 85.0%**.
- The duck in the forest: p(waterbird) **0.001 → 0.647**: now "waterbird".
- The price, honestly: landbirds on land drop 98.8% → 93.1%, and the training-mix score falls 96.5% → 91.5%.
  It was partly scoring well by using the shortcut.
- Reweighting the original training data barely helps (worst 73.8%): there are only 56 waterbirds on land to learn from.

## Script-safe numbers

- 56 of 4,795 training photos: waterbird on land. Mallards: 21 on water, 0 on land.
- 100% on training photos; 96.5% on photos like them.
- Landbird on land 98.8%; waterbird on land 69.2%.
- Duck in a forest: 99.9% sure it's a landbird. After the repair: waterbird.
- Repair with 1,199 balanced photos: worst group 69.2% → 85.0%.
