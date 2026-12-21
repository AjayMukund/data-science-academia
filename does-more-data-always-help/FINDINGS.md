# Does more data always make an AI better? A learning curve, measured (2026-12-21)

Reproduce: `python experiment.py` (about 2.5 minutes on our laptop; numpy + scipy). Raw: `out/results.json`.
Data: Large Movie Review Dataset (Maas et al., ACL 2011; "IMDb"), parquet copy of stanfordnlp/imdb on Hugging Face:
25,000 training and 25,000 test reviews, half positive (7-10 stars), half negative (1-4 stars).

## Setup

- Task: is a review positive or negative?
- For each training size, draw that many reviews (balanced), build the vocabulary from them only, train, and score
  on all 25,000 test reviews. Five random draws per size (one at 25,000, the whole set).
- Two models from scratch: logistic regression on which words appear (L2, L-BFGS), and naive Bayes on word counts.

## Numbers (test accuracy, mean of the draws)

| training reviews | logistic regression | naive Bayes | words it has seen |
|---|---|---|---|
| 20 | 58.1% | 60.5% | 1,607 |
| 50 | 64.3% | 65.6% | 3,027 |
| 100 | 68.6% | 71.3% | 4,733 |
| 200 | 72.8% | 73.3% | 7,397 |
| 500 | 77.7% | 77.1% | 12,628 |
| 1,000 | 80.8% | 79.1% | 18,660 |
| 2,000 | 82.7% | 80.2% | 26,650 |
| 5,000 | 85.0% | 81.0% | 41,864 |
| 10,000 | 86.1% | 81.1% | 57,401 |
| 25,000 | **87.0%** | **81.3%** | 85,680 |

- **Diminishing returns:** 20 -> 1,000 reviews (50x): +22.7 points. 1,000 -> 25,000 (25x): +6.2 points.
  10,000 -> 25,000 (15,000 more reviews): **+0.8 points**.
- **The simpler model stops learning first:** naive Bayes gains 0.3 points from 5,000 to 25,000 (81.0% -> 81.3%);
  logistic regression still gains 2 points over the same stretch.
- Even at 25,000 reviews, 13 in 100 test reviews are misread.

### Reviews that more data never fixes (logistic regression, every size from 20 to 25,000)

- 6546 (negative, 1-4 stars): "Masterpiece. Carrot Top blows the screen away. Never has one movie captured the
  essence of the human spirit quite like "Chairman of the Board." 10/10... don't miss this instant classic." -
  sarcasm; called positive at 25,000.
- 11186 (negative): "I couldn't stop laughing, I caught this again on late night TV..." - called positive at 25,000.
- 16581 (positive): "This movie turned out to be better than I had expected it to be..." - called negative at every size.

### A review more data does fix

- 7603 (negative): "What a stinker!!! I swear this movie was written by a computer that took a whole pile of other
  movies and merged them all together into this platypus of film. Ouch!" - right at every size from 2,000 up
  (wrong at 50 through 1,000 in the first draw; right at 20 by luck).

## Honest limits

- Word-count models can't see word order, so sarcasm and "better than expected" are beyond them at any data size:
  the plateau is partly the model's ceiling, not the data's. Bigger models trained on more data reach about 95% on
  this set (published results), so "more data" helps more when the model can use it.
- One dataset, one task, English only. The curve's shape (fast, then slow) is typical; the exact numbers are not.
