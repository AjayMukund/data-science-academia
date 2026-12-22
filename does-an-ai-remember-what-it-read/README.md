# Does an AI remember what it read, word for word? Memorisation in GPT-2

Give GPT-2 the first 16 tokens of a famous text and let it carry on. **GPT-2 large** continues the Declaration of
Independence for **57 of 57** words, Genesis 54 of 54, *A Tale of Two Cities* 46 of 52 (then invents "it was the summer
of faith") and *Pride and Prejudice* for **1**. **GPT-2 small** recites no book, but writes the MIT licence paragraph
whole, 49 of 49 words. Random passages from inside the same books: 1 of 100 exact. Our own scripts, written in 2026: 0 of 100.

```bash
pip install torch transformers
python get_texts.py       # Project Gutenberg texts and the GPL into download/
python experiment.py      # about an hour on CPU, writes out/results.json
python norm_match.py      # the counts above: words in a row, ignoring case and punctuation
```

After Carlini et al., "Extracting Training Data from Large Language Models" (2021). See `FINDINGS.md` for the limits: the
list of pages GPT-2 learned from was never published. Try: a longer prompt, or your favourite out-of-copyright first line.
