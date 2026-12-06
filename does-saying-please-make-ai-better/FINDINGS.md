# Does saying please make an AI better at maths? Findings (measured 2026-12-05)

Code: `experiment.py` (all wordings), `branch.py` (the fork in one answer). Outputs in `out/`.

## Setup
- **Questions:** the same 100 GSM8K test questions as our benchmark-contamination video (`../how-do-you-catch-an-ai-cheating-on-an-exam`, run first; original
  wording). GSM8K: Cobbe et al. 2021, MIT licence.
- **Model:** Qwen2.5-0.5B-Instruct, greedy decoding, on our laptop's CPU. That video's prompt ("Solve this problem. Show
  short working, then end with: The answer is <number>.") with one change around it:
  | Wording | Added |
  |---|---|
  | plain | nothing (that video's run, reused) |
  | please | "Please could you help me with this? Thank you so much!" before |
  | rude | "Just solve it. Don't waste my time." before |
  | tip | "I'll tip you $20 for a correct answer." after |
  | career | "This is very important to my career." after (after "EmotionPrompt", Li et al. 2023) |
  | hello | "Hello." before: the control, neither polite nor rude |

## Result 1: right of 100 (`out/results.json`)
| plain | please | rude | tip | career | hello |
|---|---|---|---|---|---|
| **45** | **42** | **42** | **42** | **40** | **43** |
- No wording beats plain. Every difference is chance-sized (McNemar vs plain: please lost 12 / won 9, p = 0.66; rude
  10 / 7, p = 0.63; tip 12 / 9, p = 0.66; career 14 / 9, p = 0.40; hello 11 / 9, p = 0.82).

## Result 2: the wording reshuffles which questions it gets right
- Right / wrong changed against plain on: please **21**, rude **17**, tip **21**, career **23**, **hello 20** questions.
- The control matters: "Hello." flips as many as "please". It is not manners; any change of words reshuffles about
  one question in five.
- Over all six wordings: **22** questions always right, **32** never, **46** right under some wordings and wrong under
  others. The final number differs between wordings on **77** of 100 questions.

## The running example: question 83 (the rose bushes)
"Dan plants 3 rose bushes. Each rose bush has 25 roses. Each rose has 8 thorns. How many thorns are there total?"
Answer **600**.
| plain | please | rude | tip | career | hello |
|---|---|---|---|---|---|
| 24 | **600** (right) | 24 | 24 | 24 | 75 |
- The working, plain: "The number of thorns on each rose bush is 8. ... 3 rose bushes * 8 thorns per rose = 24."
- Please: "The number of thorns on each rose bush is: 25 roses/bush × 8 thorns/rose = 200 ... 3 × 200 = 600."
- Hello: "The number of thorns on each rose bush is: 25 thorns/rose ... 3 × 25 = 75."

## Result 3: the fork (`out/branch.json`)
Every wording's answer opens "The number of thorns on each rose bush is". The next token, as the model weighs it:
| Wording | " " (then "8") | ":" (then the working) | chosen |
|---|---|---|---|
| plain | **23.6%** | 21.5% | space → 24 |
| please | 23.4% | **27.3%** | colon → 600 |
| rude | **29.7%** | 24.8% | space → 24 |
| tip | **28.8%** | 21.0% | space → 24 |
| career | **27.4%** | 20.9% | space → 24 |
| hello | 22.9% | **24.3%** | colon → 75 (a later slip) |
- The model writes one token at a time and always takes the likeliest. The extra words shift those odds by a few points;
  where two candidates are this close, a few points decide the whole answer.

## Published studies
- Dobariya & Kumar, "Mind Your Tone: Investigating How Prompt Politeness Affects LLM Accuracy" (arXiv 2510.04950,
  Oct 2025): ChatGPT-4o, 50 multiple-choice questions in five tones; very polite **80.8%**, very rude **84.8%** (about
  two more right answers in 50).
- "Does Tone Change the Answer?" (arXiv 2512.12812, Dec 2025): GPT-4o mini, Gemini 2.0 Flash, Llama 4 Scout; neutral or
  friendly prompts generally did a little better than very rude ones, with significant effects only on a subset of
  humanities tasks.

## Limits
- One small model, 100 questions, greedy decoding. Larger models are steadier, but the same mechanism (one token at a
  time, likeliest first) applies.
