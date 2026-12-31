# How does a keyboard learn without reading your messages? Only the lessons travel

100 simulated phones, each holding 200 sentences by one real writer. A small AI practises on each phone, and only the change in its
numbers is sent back and averaged (federated learning). On new sentences by the same people, the next word is among its three
suggestions **17%** of the time when a phone learns alone, **22%** when lessons are shared, and **23%** when all text is collected.
The catch: one phone's raw lesson gives away every listed word it practised on.

```bash
pip install torch numpy
# Sentences: Tatoeba, CC BY 2.0 FR
curl -L -O https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences_detailed.tsv.bz2
python own_typing.py eng_sentences_detailed.tsv.bz2   # the 17 / 22 / 23 comparison
python federated.py eng_sentences_detailed.tsv.bz2    # round by round, and the leak
```

See `FINDINGS.md`. This is our own simulation, not a real keyboard. Tatoeba grows every week, so your numbers can differ a little.
