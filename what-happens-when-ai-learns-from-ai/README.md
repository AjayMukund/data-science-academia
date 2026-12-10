# What happens when AI learns from AI? Model collapse, measured

GPT-2 small (124M) studies 58,667 words of real Wikipedia (WikiText-2): generation 0. It writes the same amount of
text of its own; a fresh GPT-2 studies only that: generation 1. Five rounds. Perplexity on real, unseen Wikipedia
rises every round, **40.49 -> 45.60 -> 49.30 -> 53.22 -> 57.90 -> 61.15** (1.51x). Of 1,159 rarer words in the real
text (6+ letters, used 3-5 times), **226** are gone after one round of AI writing and **386** (one in three) after
five. "gunboat": 4, 2, 0. Same opening, same seed, "The castle was built in the...": generation 0 ends at Novi Sad,
a real city; generation 5 at "Novak Musaasscha", elected from a "North Caucasus Legislature" that doesn't exist.

```bash
pip install numpy torch transformers pyarrow
# WikiText-2 (raw) train and test splits as train.parquet and test.parquet in one folder,
# e.g. from the Hugging Face dataset Salesforce/wikitext, config wikitext-2-raw-v1
python experiment.py --data <that folder> --tokens 80000 --gens 5     # about 2 hours on CPU
```

See `FINDINGS.md`, including what we did NOT see (no repetition yet: five rounds shows the early stage). After
Shumailov et al., "AI models collapse when trained on recursively generated data", Nature 631 (2024). Data:
WikiText-2 (CC BY-SA 3.0). Try: more generations, a different seed, or keeping 10% real text in every round.
