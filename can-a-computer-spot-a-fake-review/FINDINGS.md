# Can a computer spot a fake hotel review better than people? (measured 2026-12-21)

Reproduce: `python experiment.py --data download/op_spam_v1.4` (seconds; numpy only). Raw: `out/results.json`.
Data: Deceptive Opinion Spam Corpus v1.4 (Ott, Choi, Cardie & Hancock; **CC BY-NC-SA 3.0**: non-commercial, fine
while the channel is not monetised), https://myleott.com/op_spam_v1.4.zip.

## Setup

- 20 Chicago hotels. 400 real 5-star reviews from TripAdvisor; 400 fakes written to order on Mechanical Turk
  ("you work for the hotel's marketing department; write a positive review"). Same for negative reviews (400 + 400).
- Our model: naive Bayes on counts of words and word pairs, plain numpy. The corpus's own 5 folds (each fold holds
  all reviews of 4 hotels), so every review is judged by a model that never saw that hotel.

## Numbers

- **Positive reviews: 714 of 800 right (89.3%).** Negative: 655 of 800 (81.9%). All 1,600: 88.3%.
- Paper's best (SVM, word pairs + LIWC): 89.8%. Ours matches it.
- **People** (Ott et al. 2011, Table 2): three volunteer judges read 160 positive reviews (fold 1: Hilton, James,
  Monaco, Sofitel): **61.9%, 56.9% and 53.1%**. Majority vote 58.1%; "skeptic" (fake if anyone says fake) 60.6%.
  The judges agreed with each other barely above chance (Fleiss' kappa 0.11). Judge 2 called only 12% fake.
- **Our model on those same 160 reviews: 135 right (84.4%).**
- Positive set mistakes: 28 fakes missed, 58 real reviews called fake.

### What gives a fake away (positive reviews, per 1,000 words; fake vs real)

| word | fake | real |
|---|---|---|
| I | 32.1 | 19.0 |
| my | 13.9 | 5.1 |
| Chicago | 12.6 | 6.1 |
| husband | 1.75 (82 uses) | 0.55 (27) |
| experience | 1.95 | 0.81 |
| luxury / vacation / spa | 1.1 / 0.9 / 1.1 | 0.1 / 0.1 / 0.1 |
| we | 10.9 | 16.2 |
| location | 1.8 | 4.4 |
| floor | 0.28 (13 uses) | 1.78 (88) |
| bathroom | 0.5 | 1.9 |
| $ | 0.21 (10 uses) | 2.99 (148) |
| small | 0.15 | 1.21 |

- In plain words: fakes talk about **who** stayed ("my husband and I", "family", "vacation") and **how it felt**
  ("luxury", "amazing", "experience"); real guests talk about **the building and the bill** (floor, bathroom,
  street, blocks, $). The paper says the same: deceptive reviews lack spatial detail and lean on first person and
  people outside the hotel.
- Fakes name the city twice as often ("Chicago" 12.6 vs 6.1 per 1,000 words).
- Surest fake: `d_amalfi_1.txt` ("...They really treat you like a VIP... I would rate this hotel 5 out of 5 stars.")

## Honest limits

- The human number is from the paper (160 reviews, three students), not measured by us. Different readers today
  might do better; the paper's point is that people are close to chance.
- The fakes were written in 2011 by paid crowd workers in a few minutes each. Professional fake-review farms, or
  fakes written by AI, may not use the same tells; a model trained on these could miss them.
- 89% means about 1 review in 9 is misjudged, and the model calls more real reviews fake (58) than it misses fakes (28).
