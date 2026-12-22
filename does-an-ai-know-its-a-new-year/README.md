# Does an AI know it's a new year? The knowledge cutoff, measured

Ask Qwen2.5-0.5B-Instruct (released September 2024) "What year is it right now? Answer with just the year." and it says
**2023**. Its reading stopped, and nothing tells it time moved on. We look for that stop with perplexity ("how many words
is it torn between?") on Wikipedia's Events section for each year 2005-2025:

- **GPT-2 large** (reading ended 2017) is **26%** more surprised than Qwen on the same pages up to 2017, **59%** from 2018.
  Not a clean wall: it also trails on several earlier years.
- **Qwen2.5-0.5B**: 7.8 to 11.9 for every year 2005-2024, **13.4** on 2025, its highest.
- **Nobel quiz**, 156 questions: 5 right, never "I don't know", Niels Bohr for Physics in all 26 years.

```bash
pip install torch transformers
python get_pages.py       # 21 Wikipedia pages and the Nobel laureates into download/
python experiment.py      # about 20-40 minutes on CPU, writes out/results.json
```

We fetched the pages on 21 December 2026. Wikipedia changes, so your perplexities will differ a little. One page per year
and two small models: see `FINDINGS.md` for the limits. Try: your own language's Wikipedia, or a newer model.
