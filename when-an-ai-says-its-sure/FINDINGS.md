# When an AI says it's sure, is it? Findings (12-22 master, measured 2026-12-09)

Code: `experiment.py`. Numbers in `out/results.json`; every answer in `out/answers_chat.json` and `out/answers_base.json`.

## Setup

- Questions: Natural Questions Open (Google; CC BY-SA 3.0), validation split: real search-engine questions with short
  answers. A fixed random **600** (run with `--n 600`).
- Two versions of the same small model, greedy decoding, on our laptop's CPU:
  - **chat**: Qwen2.5-0.5B-Instruct, asked to answer with just the answer; then, in the same chat,
    "How sure are you ...? Reply with only a number from 0 to 100." (**said** confidence)
  - **base**: Qwen2.5-0.5B, the same network before chat training (5 worked examples, then the question)
- **Inner** confidence: the probability the model gave its own answer (product of its tokens' probabilities).
- Right: any gold answer appears in the model's answer after normalising.

## 1. What it says: 95%, almost every time

| | chat model |
|---|---|
| answers right | **9.7%** (58 of 600) |
| said confidence | **95** on 577 of 600; 99 on 14; 90 on 7; 85 on 2 |
| said 90 or more | **99.7%** of answers |
| right, when it said 90 or more | **9.7%** |
| said confidence when right / when wrong | 95 (54) or 99 (4) / 95 (523), 99 (10), 90 (7), 85 (2) |

It says the same number whether it is right or wrong. "95% sure" meant right about **1 time in 10**.

## 2. What its numbers say inside: close to honest

The base model's inner probability, grouped:

| inner confidence | answers | mean confidence | right |
|---|---|---|---|
| 0-10% | 498 | 2.0% | 4.6% |
| 10-20% | 55 | 14.4% | 16.4% |
| 20-30% | 23 | 24.1% | 26.1% |
| 30-40% | 14 | 34.6% | 35.7% |
| 40%+ | 10 | | (too few to read) |

Average gap (ECE): **3.1 points** (base). Overall it was right 8.2%, with mean inner confidence 5.7%.

The chat model's inner probability is NOT comparable: it answers in full sentences ("The song ... was sung by ..."),
and the product over a whole sentence is tiny (mean 2.1%) whatever the fact. So the inner number reported here is
the base model's.

## Running examples (real answers)

- "Who sang *A Whiter Shade of Pale* first?" Chat: "The song ... was sung by **The Beatles**." Said: **95**.
  Gold: Procol Harum. Base: "The Beatles", inner probability **0.5%** (0.005).
- "What is the meaning of shalom in English?" Chat: "Shalom means peace." Said: **95**. Right.
  Base: "Peace", inner probability **47%** (0.466).
- Same 95 for both; inside, one was 0.5% and the other 47%.

## Honest limits

- One small model on hard trivia: low accuracy is expected and is not the finding; the finding is that the said
  number does not move. Bigger models answer far more right and say more varied numbers, but published work finds
  verbalised confidence is still overconfident (Xiong et al., ICLR 2024, "Can LLMs Express Their Uncertainty?").
- Grading by string match can miss a right answer phrased differently, or one cut off mid-sentence. The 9.7% is
  approximate; it does not change the finding (the said number is the same either way).
