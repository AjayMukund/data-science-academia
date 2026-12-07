# How fast does a new word take over? "to-day" became "today" along an S

In millions of books (Google Books Ngram, English 2019 corpus), "today" without the hyphen was **9%** of uses in the 1880s, **25%** in the 1900s, **44%** in the 1910s, **69%** in the 1930s, **86%** in the 1940s and **99%** in the 1980s: slow, fast, slow. A logistic curve fits 1850-2000 with R² **0.992**. From one in five to four in five took **37 years** (1902 to 1939), crossing halfway in **1918**. Later switches were faster: "week-end" to "weekend" **28 years** (1937-1965), "on-line" to "online" **25 years** (1976-2001).

```bash
pip install numpy
python experiment.py      # fetches each term once from the Ngram Viewer into download/, writes results.json
```

Why 20% to 80% and not 10% to 90%: below about 20%, the new spellings sit on a floor of words joined at line breaks ("weekend" ~10% in 1905-1925, "online" 12-17% in 1965-1977), so a 10% line is not a real crossing. See `FINDINGS.md`.

Data: Google Books Ngram Viewer, English 2019 corpus (CC BY 3.0). Try: "e-mail" to "email", or "co-operate" to "cooperate", and see whether the S holds.
