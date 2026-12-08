# Does AI understand the word "not"? Negation in semantic search, measured

all-MiniLM-L6-v2 over 3,801 Wikibooks Cookbook recipes. "cookies without nuts": the top result is **Peanut Butter
Cookies (Egg-Free)**, and 6 of the top 10 contain nuts or peanuts, exactly as many as for "cookies with nuts"; the
two queries share 9 of their top 10. Their embeddings: cosine **0.959** ("nut-free cookies": 0.892). On NevIR
(1,383 negation pairs) the model is fully right on **7.1%** of pairs, against 25% for random, and gives both
opposite questions the same passage 90.5% of the time.

```bash
pip install numpy torch transformers pyarrow
python fetch_cookbook.py      # a few minutes; writes download/cookbook.json
python experiment.py          # downloads the model and NevIR's test split
```

See `FINDINGS.md`. Data: Wikibooks Cookbook (CC BY-SA 4.0); NevIR (Weller, Lawrie, Van Durme, EACL 2024; MIT).
Model: all-MiniLM-L6-v2 (Apache 2.0). Try: a larger embedding model, or a cross-encoder re-ranker on the top 50.
