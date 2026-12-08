# Why does an AI forget the old when it learns something new? Findings (12-20 master, measured 2026-12-08)

Code: `experiment.py` (plain numpy, under a minute on our laptop). Seed 0. Every number below is in `out/results.json`.

## Setup

- MNIST (LeCun, Cortes, Burges; CC BY-SA 3.0). Training: 30,596 examples of 0-4, 29,404 of 5-9.
  Test: 5,139 of 0-4, 4,861 of 5-9.
- The network from our handwriting video: 784 -> 64 -> 10, ReLU, softmax; mini-batches of 64, learning rate 0.1.
- Phase A: 3 passes over 0-4 only. Phase B: 3 passes over 5-9 only (1,380 steps), same network, nothing else changed.

## Results

| | old digits 0-4 | new digits 5-9 |
|---|---|---|
| after learning 0-4 | **98.2%** | 0.0% |
| after then learning 5-9 only | **0.0%** | 97.0% |
| one network on all ten from the start (baseline) | 96.8% | 94.4% |

- **Speed:** old-digit accuracy falls below half after **10 steps** (640 examples of new digits):
  94.7% after step 1, 77.4% after 6, 47.9% after 10, 20.1% after 20, 5.0% after 80, 0.0% at the end.
- **Every old digit gets a new answer:** 100.0% of the 5,139 old test digits are answered with a digit from 5-9.
  The 3s become 5 (575) or 8 (331); the 4s become 9 (829 of 982); the 0s become 5 or 6; the 1s become 7 or 8.
- **The running example:** test image #30, a 3 (`out/three_test30.png`). After phase A: "3" at 99.99%.
  During phase B: still "3" for 8 steps (98.1% -> 28.2%), "9" at step 9, "5" from step 20.
  At the end: **"5", 94.5% sure**; "3" at 0.04%.

## The fix: replay (keep showing some old examples)

Phase B again from the same phase-A network, each batch of 64 carrying some old 0-4 examples:

| old examples per batch of 64 | old 0-4 | new 5-9 |
|---|---|---|
| 0 | 0.0% | 97.0% |
| 1 | 63.6% | 96.7% |
| 3 | 83.2% | 96.5% |
| 6 | 85.9% | 96.3% |
| 32 (half) | 96.7% | 93.1% |

## Inside the network: it can still see a 3

After phase B, freeze the hidden layer and retrain only the last layer (64 -> 10) on **500** mixed training examples:
old 0-4 back to **92.9%**, new 5-9 88.6%. The 64 features learned from 0-4 mostly survived; what was overwritten is
mainly the last step that turns features into an answer. (Honest caveat: in bigger networks forgetting reaches deeper
layers too; this is one small network.)

## Context (verified)

- The effect was named "catastrophic interference" by McCloskey & Cohen (1989); replay/rehearsal is the classic fix
  (Ratcliff 1990, Robins 1995). Elastic weight consolidation: Kirkpatrick et al., PNAS 2017.
- Why it matters for chatbots: fine-tuning a model on one narrow task can lower its scores on others; companies mix
  in older training data for the same reason (replay). Say "can", not "always".
