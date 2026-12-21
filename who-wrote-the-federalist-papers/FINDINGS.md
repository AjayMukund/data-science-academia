# Who wrote the disputed Federalist Papers? Authorship from the little words (measured 2026-12-21)

Reproduce: `python experiment.py` (seconds; numpy only). Raw numbers: `out/results.json`.
Text: The Federalist Papers, Project Gutenberg #1404 (public domain), downloaded to `download/pg1404.txt`.

## Setup

- 85 essays, 1787-88, all signed "Publius". Hamilton 51, Madison 14, Jay 5, Madison with Hamilton 3, and **12
  disputed** (Nos. 49-58, 62, 63) that both men later claimed. (This Gutenberg edition prints "MADISON" over the
  disputed ones, so they are set by number.)
- Features: how often each of Mosteller & Wallace's 70 "function words" (the, of, upon, by, on, to, ...) appears, per
  1,000 words. No topic words at all.
- Model: logistic regression on those 70 rates (plain numpy), Hamilton vs Madison only, classes balanced.
- Checked by leave-one-out on the 65 essays of known single authorship, then trained on all 65 and applied to the 12.

## Numbers

- Leave-one-out on the known essays: **63 of 65 right** (the two misses: Hamilton's Nos. 6 and 13, both at 55% Madison).
- The 12 disputed: **11 called Madison**, most at 92-100%. **No. 55 is the close one: 42% Madison** (so Hamilton by
  a hair). Mosteller & Wallace (1964) also found No. 55 their weakest case, though they still gave it to Madison.
- The three joint essays (18-20): 98-100% Madison, which fits the record that Madison wrote most of them.

### The word "upon" (the running example)

| | essays | words | uses of "upon" | per 1,000 words | essays with none |
|---|---|---|---|---|---|
| Hamilton | 51 | 113,416 | **374** | 3.25 | **0 of 51** |
| Madison | 14 | 38,911 | **7** | 0.16 | 11 of 14 |
| disputed | 12 | 24,192 | **3** | 0.16 | 10 of 12 |

- Hamilton used "upon" in every single essay. In the 24,192 disputed words it appears 3 times.
- "while" vs "whilst": Hamilton 36 "while", 1 "whilst"; Madison 0 "while", 12 "whilst"; disputed 0 "while", 9 "whilst".
- "on" and "by" go the other way: Madison writes "on" 7.6 and "by" 11.5 times per 1,000 words, Hamilton 3.4 and 7.2;
  the disputed essays 8.0 and 11.1 (Madison's rates).
- Biggest model weights (+ = Madison): upon (-), on (+), there (-), by (+), to (-).

## Honest limits

- This is a re-run of a 1964 study on the same famous case; the answer (Madison) was not in doubt to historians
  after it. What we show is that the method works from scratch, on our laptop, in seconds.
- One edition of the text (Gutenberg #1404); spelling and punctuation follow it.
- Our model is simpler than Mosteller & Wallace's Bayesian one; their final odds were much stronger than our
  probabilities. No. 55 sits on the line in ours.
- Two of 65 known essays were misread in the leave-one-out check: the method is good, not perfect.

## Source

Mosteller, F. & Wallace, D. L. (1964), *Inference and Disputed Authorship: The Federalist*. Addison-Wesley.
