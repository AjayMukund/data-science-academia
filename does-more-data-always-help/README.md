# Does more data always make an AI better? A learning curve

Positive or negative? Logistic regression on word counts, trained on 20 to 25,000 IMDb reviews (five random draws
per size), always tested on the same 25,000 held-out reviews: **58%** at 20, **69%** at 100, **81%** at 1,000, **85%** at
5,000, **86%** at 10,000, **87%** at 25,000. The first thousand reviews were worth 23 points; the last 15,000 less than
one. Naive Bayes stops at **81%**. "What a stinker!!!" is fixed from 2,000 reviews on; a sarcastic "Masterpiece...
10/10" (rated negative) is called positive at every size from 1,000 to 25,000.

```bash
pip install numpy scipy pyarrow
# the IMDb train and test splits (Hugging Face stanfordnlp/imdb, plain_text) as download/train.parquet and
# download/test.parquet
python experiment.py            # a few minutes on CPU
```

See `FINDINGS.md`. Data: Maas et al., "Learning Word Vectors for Sentiment Analysis" (ACL 2011). Try: word pairs as
features, or a curve for each model on a log scale.
