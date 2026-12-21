# Who wrote the disputed Federalist Papers? The little words

Hamilton wrote "upon" **374** times in his 51 essays (in every one, 3.25 per 1,000 words); Madison 7 times in 14; the
twelve disputed essays **3** times in 24,192 words. "while": 36 / 0 / 0; "whilst": 1 / 12 / 9. Logistic regression on
the rates of Mosteller and Wallace's 70 function words: **63 of 65** known essays right, leaving one out at a time.
Disputed: **11 of 12** to Madison, all above 90%; No. 55 at **42%**, the case Mosteller and Wallace (1964) also
found hardest.

```bash
pip install numpy
# Project Gutenberg eBook #1404 as download/pg1404.txt: https://www.gutenberg.org/cache/epub/1404/pg1404.txt
python experiment.py            # seconds
```

See `FINDINGS.md`. After Mosteller and Wallace, "Inference and Disputed Authorship: The Federalist" (1964). Try:
only "upon", "whilst" and "on"; or a different set of function words.
