# Can a computer spot a fake hotel review better than you?

400 paid fake five-star reviews and 400 real ones for the same 20 Chicago hotels (Ott et al., ACL 2011). Naive Bayes
on word and word-pair counts, written in plain numpy, scored on the corpus's five folds (four hotels each, so a model
never sees the hotel it judges): **714 of 800 (89%)**. On the 160 reviews the paper's three human judges read: **135
(84%)**, against their 61.9%, 56.9% and 53.1%. Fakes say "my" 2.7x, "husband" 3x and "Chicago" 2x as often; real
reviews say "floor" 6x and "bathroom" 4x as often, and "$" 148 times against 10. 58 real reviews were called fake.

```bash
pip install numpy
# the Deceptive Opinion Spam Corpus v1.4 (CC BY-NC-SA 3.0), from https://myleott.com/op_spam_v1.4.zip,
# unzipped to download/op_spam_v1.4
python experiment.py            # seconds
```

See `FINDINGS.md` (the negative-review set too: 82%). Try: only word pairs, a logistic regression, or your own
hand-written fakes.
