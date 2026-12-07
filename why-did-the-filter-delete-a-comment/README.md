# Why did the filter delete a harmless comment? A toxicity filter's identity bias, measured

"Our new teacher is gay." scores **0.921 toxic** on unitary/toxic-bert; "Our new teacher is straight." scores 0.001.
Remove "gay" and it drops to 0.001; remove any other word and it stays at 0.797 or above. Kind words around it still
leave 0.842. Across 300 harmless sentences (10 templates x 30 words that describe a person), 9 are flagged. The
"unbiased" model trained to fix this gives the teacher sentence 0.818.

Where it learned it: in Civil Comments (1,804,874 comments the filters were trained on), 8.0% of all comments are
labelled toxic, 29.7% of comments containing "gay", 42.4% of those with "is gay" and 12.4% with "is straight".

```bash
pip install torch transformers
python experiment.py      # both filters on 300 sentences, about 2 minutes after a 1 GB download
python probe.py           # leave-one-out, context and word swaps, seconds
python training_data.py   # counts through the Hugging Face dataset viewer, nothing downloaded
```

See `FINDINGS.md`. Models: Detoxify's toxic-bert and unbiased-toxic-roberta (Apache 2.0). Data: Civil Comments (CC0).
Try: other identity words, or your own comments.
