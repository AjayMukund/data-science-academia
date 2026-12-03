# Can AI hear sarcasm? Findings (measured 2026-12-03)

`experiment.py` on our laptop's CPU (about 3 minutes). Models: `distilbert-base-uncased-finetuned-sst-2-english`
(Apache 2.0; trained on film-review sentences, positive or negative) and `cardiffnlp/twitter-roberta-base-
sentiment-latest` (CC BY 4.0; tweets, positive / neutral / negative). Sentences: 40 pairs we wrote, the same
praise word meant and sarcastic (listed in `experiment.py`). Headlines: News Headlines Dataset for Sarcasm
Detection (Misra & Arora 2023): 28,619 headlines, 13,634 sarcastic (The Onion), the rest sincere (HuffPost).

## 1. A sentiment model on sarcasm

| | called positive | called negative |
|---|---|---|
| Review model (SST-2), 40 sincere sentences | 38 | 2 |
| Review model (SST-2), **40 sarcastic sentences** | **26** | 14 |
| Tweet model, 40 sincere | 40 | 0 |
| Tweet model, **40 sarcastic** | **33** | 5 (2 neutral) |

- **"Oh great, another Monday."** - review model: **positive, 99.8%**. Tweet model: positive 59%, neutral 26%,
  negative 16%.
- Also called positive at 99.9-100%: "How lovely, a parking fine.", "Thank you for replying three weeks later.",
  "Great job locking the keys in the car.", "Lovely weather. It has rained for nine days straight."
- It catches the ones with a plainly bad word: "I'm so happy my flight got cancelled." (positive 0.1%),
  "Perfect timing, the battery died mid-call." (0.1%).

## 2. A model taught sarcasm

Each headline turned into 384 numbers by all-MiniLM-L6-v2 (Apache 2.0); a logistic regression fitted on 80%
(22,895 headlines, seed 0), tested on the other 5,724.

| On the 5,724 test headlines | |
|---|---|
| Always guess "sincere" | 52.5% right |
| The review model's "negative" used as "sarcastic" | 55.6% right (negative for 67.9% of sarcastic, 55.5% of sincere) |
| **The sarcasm model** | **77.7% right**: catches 73.5% of sarcastic headlines, wrongly flags 18.4% of sincere ones |

## 3. The model taught sarcasm, on our sentences

| | flagged sarcastic |
|---|---|
| 40 sarcastic sentences | **14** |
| 40 sincere sentences | **6** (e.g. "Brilliant, you fixed the bug." 73%) |
| "Oh great, another Monday." | **8%** sarcastic |

It learned what a sarcastic *headline* looks like - The Onion's style - not sarcasm. 78% on headlines like the
ones it saw; on everyday sentences it catches about one sarcastic sentence in three.

## What this does not show

- The 40 pairs are ours, written for the test, not a public benchmark.
- Large chat models were not tested here (they need far more memory than our laptop); they may do better,
  especially with context - who is speaking, and about what.
- The headline dataset carries a source signal (The Onion vs HuffPost), which is part of why 77.7% does
  not carry over.
