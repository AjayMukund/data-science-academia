# How does your phone know "teh" means "the"? Edit distance + word frequency

A spell-checker in a few lines (Peter Norvig's recipe): find every string one small edit away (delete, insert, change, or swap two neighbouring letters), keep the real words, pick the one seen most often. **"teh" has 182 strings one edit away, 8 of them real words; "the" appears 80,030 times in 1.1 million words of books, "ten" 219.** On 670 real misspellings (Birkbeck spelling error corpus), 3 in 4 are one edit from the right word and the corrector fixes 70.4%. It fails where counting can't see context: "futher" becomes "father" (533 uses) instead of "further" (138).

```bash
python experiment.py      # plain Python; downloads big.txt and the test sets from norvig.com
python breakdown.py       # why the misses miss
```

See `FINDINGS.md`. Try: add a bigram count so the word before the typo can break ties ("go futher" vs "my futher").
