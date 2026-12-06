# How do you catch an AI cheating on an exam? Findings (measured 2026-12-03)

Code: `experiment.py` (questions + answers), `probe.py` (memory probe). Outputs in `out/`.

## Setup
- **Test:** GSM8K (Cobbe et al., 2021, MIT licence), grade-school maths word problems. The test set has 1,319 questions
  and has been public since October 2021.
- **Questions:** the first 100 test questions that pass the rebuild rules (taken from the first ~334). Each gets two new
  copies:
  - *names*: every first name swapped, so the sums and the answer stay the same;
  - *numbers*: names swapped and the numbers changed. The worked solution's own steps are re-run on the new numbers,
    so every new answer is exact.
- **Model:** Qwen2.5-0.5B-Instruct (2024), answering with greedy decoding and the same prompt every time, on CPU.

## Result 1: the three versions (`out/results.json`)
| Version | Right of 100 |
|---|---|
| Original | **45** |
| New names | **43** |
| New names + numbers | **41** |

- Between original and numbers, **14** went right → wrong and **10** went wrong → right. McNemar's exact two-sided test on 24
  discordant pairs: **p = 0.54**. The 4-point drop is the size chance gives. No evidence of memorising.

## Result 2: memory probe (`out/probe.json`, base models)
The model gets the first half of each question's words, then continues with greedy decoding. We count how many of the next 12
words match the published text, stopping at the first miss.

| Model | Published questions | Changed-numbers questions | Full 12-word matches | 5+ words |
|---|---|---|---|---|
| Qwen2.5-0.5B (2024) | **0.80** words | **0.83** words | 0 / 0 | 1 / 1 |
| GPT-2 large (2019, before GSM8K existed: control) | **0.57** words | **0.58** words | 0 / 0 | 1 / 1 |

- Qwen continues the published questions no better than questions nobody has seen (0.80 vs 0.83 words). It is only slightly
  ahead of a model that cannot have seen the test (0.57 vs 0.58). No sign it memorised the test text.
- GPT-2 large is loaded from cached weights with GPT-2's tokenizer and its published shape (36 layers × 1280 × 20 heads): see `probe.py`.

## The running example: question 134
- **Tom** gets 4 car washes a month at $15 each. How much in a year? The model answers **720** (4 × 12 × 15, right).
- **Lena** (names only, the same sums) gets **180**, which is wrong. Its working: "Monthly cost = $15", × 12. It dropped the 4 washes a month.
- **Lena**, $12 a wash: the answer is 576 and it gets **144** (12 × 12), the same slip.
- One question looks guilty. Across all 100, flips run both ways (14 vs 10).

## Published study: GSM1k (Zhang et al., Scale AI; arXiv 2405.00332, NeurIPS 2024 Datasets & Benchmarks)
- **1,205** new problems written by people in GSM8K's style. No LLM was used, and the set is not public.
- Current version (v4): "accuracy drops of up to **8%**" (v1 said 13%).
- Phi and Mistral families: "systematic tendencies to perform stronger on GSM8k ... for almost every release and scale". **Phi-2:
  a 6% drop.**
- Frontier models: "Gemini, GPT, and Claude show little to no signs of overfitting."
- Models more likely to generate GSM8K text had bigger gaps: a Spearman rank correlation of **0.36** (p = 0.03).

## Limits
- Our model is small: it gets 45 of 100 right.
- A clean result for this model says nothing about larger ones. We could not run frontier models on our laptop.
