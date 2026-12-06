# Why does AI get worse at maths as the numbers get longer? Findings (measured 2026-12-04)

Code: `experiment.py` (the chatbot on sums), `train_tiny.py` (two tiny models trained from scratch). Outputs in `out/`.

## Setup
- **Model:** Qwen2.5-0.5B-Instruct (2024), greedy decoding, CPU. Prompt: "What is A + B? Reply with the number only."
- **Sums:** 100 random problems per size, both numbers with n digits (seed 0). Addition n = 1..12, multiplication n = 1..5.
  An answer is right only if the number matches exactly.

## Result 1: right answers out of 100 (`out/results.json`)
| Digits per number | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Add** | 96 | 93 | 77 | 70 | 57 | 25 | 16 | 7 | 4 | 0 | 0 | 0 |
| **Multiply** | 93 | 52 | 0 | 0 | 0 | | | | | | | |

## Result 2: how the numbers reach the model (`out/tokens.json`)
| Number | Qwen pieces | GPT-2 pieces |
|---|---|---|
| 48 | 4 · 8 | 48 |
| 1234 | 1 · 2 · 3 · 4 | 12 · 34 |
| 12345 | 1 · 2 · 3 · 4 · 5 | 123 · 45 |
| 39071 | 3 · 9 · 0 · 7 · 1 | 39 · 07 · 1 |
| 8270455 | one piece per digit | 8 · 270 · 455 |
| 1000000 | one piece per digit | 1 · 000000 |
- Qwen reads every number one digit at a time, so its failures are not a chunking accident: it sees every digit and
  still gets long sums wrong.

## Result 3: what the wrong answers look like (`out/answers.json`)
- Wrong answers are usually the right length with a few digits wrong (median 1 wrong digit at 3-4 digits, 2 at 5-7,
  4 at 8-9), not nonsense.
- **Short sums (2-5 digits): 66 of 103 wrong answers are exactly one digit off by one** (a difference of 1, 10, 100 ...):
  a carry guessed or missed. Over 2-9 digits it is 111 of 451, and 76 of those 111 are too high (a carry that
  was not there).
- **Carries are not the cause by themselves:** 3-digit sums with no carry at all were right only 9 of 15 times. The
  misses invent a carry into the front: 470 + 426 = 896, it wrote **996**; 345 + 452 = 797, it wrote **897**;
  3524 + 4154 = 7678, it wrote **8678**; 27181 + 71001 = 98182, it wrote **108182**.
- The 6 no-carry 3-digit misses: 3 add exactly 100 (an invented carry into the first digit: 104 + 480 → 684,
  470 + 426 → 996, 345 + 452 → 897); 138 + 820 → 948 (a 10 short); 200 + 739 → 2739 and 113 + 485 → 1628 (garbled).
- Why: the model writes the answer left to right, so it must commit to the first digit before it has worked the
  columns to its right, where a carry would come from. Adding by hand starts at the right for exactly this reason.
- Long sums go wrong in many places: 1836914140 + 3178849619 = 5015763759, it wrote 5015743729 (two digits);
  5342838598 + 6472005985 = 11814844583, it wrote 128132495434 (a digit too many).

## Result 4: write the answer backwards (`out/tiny.json`, run 2026-12-04)
Two identical 4-layer models (**798,732** numbers each) trained from scratch on 5-digit sums, same seed, same training
sums, 128 sums a step; the only difference is whether the answer is written left to right or last digit first. Tested
every 250 steps on the same 1,000 unseen sums (exact match). After Lee et al., "Teaching Arithmetic to Small
Transformers" (ICLR 2024).
| Sums seen | 32,000 | 64,000 | 96,000 | 128,000 | 192,000 | 224,000 | 512,000 |
|---|---|---|---|---|---|---|---|
| Forward (left to right) | 0% | **0%** | 44.3% | 79.9% | 97.5% | 99.3% | 99.9% |
| **Reversed** (last digit first) | 0% | **99.9%** | 100% | 100% | 100% | 100% | 100% |
- Reversed is near perfect after **64,000** sums, when forward still gets **none** right. Forward needs about
  **224,000** to pass 99%, three and a half times as many, and still ends at 999 of 1,000.
- Forward's last miss is in the second answer column from the left; reversed makes none.
- Why: written last digit first, each answer digit needs only its own column and the carry just written. Written left
  to right, the first digit depends on every column to its right.

## Limits
- One small model. Larger chatbots add much longer numbers correctly, and many now hand sums to a calculator (our
  `give-an-ai-a-calculator`) or work them step by step (`why-does-an-ai-get-maths-right-when-it-shows-its-working`).
