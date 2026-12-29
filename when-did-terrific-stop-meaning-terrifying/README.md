# When did "terrific" stop meaning terrifying?

One set of word vectors per decade, 1830s to 2000s. We score how close "terrific" sits to six frightening words and to
eight words of praise. Fright leads **38 to 15** in the 1830s, it is almost a tie in the 1980s (**39 to 37**), and praise
leads from the 1990s (**38 to 33**).

```bash
pip install numpy
# HistWords, COHA word vectors (Hamilton, Leskovec, Jurafsky; PDDL): coha-word_sgns.zip
# from https://nlp.stanford.edu/projects/histwords
python terrific.py coha-word_sgns.zip      # closest words in each decade, and control words that should not move
python fixed_lists.py coha-word_sgns.zip   # the scores, using only words present in every decade
```

See `FINDINGS.md`. Try: "awful", "nice" or "broadcast" in place of "terrific".
