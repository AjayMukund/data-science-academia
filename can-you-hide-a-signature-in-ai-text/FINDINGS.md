# Can you hide a secret signature inside AI text? A green-list watermark — measured (2026-11-25)

**Method:** Kirchenbauer et al. (2023), "A Watermark for Large Language Models". Before every word-piece, the previous
piece and a secret key pick a random **quarter** of the vocabulary (the "green list"); green pieces get **+2.0** on
their score. The checker needs only the key: count green pieces, z = (green - n/4) / sqrt(n x 3/16), flag when
**z > 4** (about 1 in 30,000 by luck).
**Writer:** Qwen2.5-0.5B-Instruct (Apache 2.0), vocabulary **151,936** pieces, its own default sampling (temperature
0.7, top-p 0.8, top-k 20), the AI Detector master's 50 topics and prompts. **Human:** the same 50 Wikipedia openings
(CC BY-SA 4.0). **Unmarked AI:** that master's 50 paragraphs. **Code:** `experiment.py` → `out/results.json`,
`out/texts.json` (seeded, our laptop's CPU).

## 50 topics each
| text | flagged as marked | median green share | median z |
|---|---|---|---|
| marked AI | **46 of 50** | 50% | 6.3 |
| unmarked AI (same model) | **0 of 50** | 24% | -0.4 |
| human (Wikipedia) | **0 of 50** | 24% | -0.4 |
| marked, then reworded by the same AI with no mark | **16 of 50** (34 escape) | 38% | 3.0 |
| marked, every 5th word deleted (crude) | 24 of 50 | 43% | 3.9 |
- The 4 marked misses were just under the bar: z 3.3-3.9 (Guitar, Train, Cheese, Telescope).
- Human max z 3.1, unmarked AI max 2.6: nobody innocent came near 4.

## The Moon, followed
- Marked: **115 pieces, 58 green (50%)**, z **6.3** (by luck: about 1 in 7 billion; say "less than once in a billion").
- Unmarked AI Moon (the AI Detector's): 126 pieces, 26 green (21%). Wikipedia's Moon: 151 pieces, 34 green (23%).
- Length matters: first 10 pieces 4 green (z 1.1, looks like luck); first 25: 10 green (z 1.7); first 50: 27 green
  (**z 4.7, caught**).
- Reworded Moon: 104 pieces, 45 green, z 4.3: still caught (the rewrite kept many of the same words). Most rewrites
  changed more.
- The marked Moon is fluent and wrong: "home to diverse environments and ecosystems", formed "38 million years ago".
  The mark says who wrote it, not whether it is true.

## Cautions
- A small model, ~100-word paragraphs, one key, one setting (quarter, +2.0). Real systems (e.g. Google's SynthID Text,
  published 2024) differ in detail; say "companies have started building them", no product claims.
- The rewrite used a 0.5B model; a stronger paraphraser would likely strip more. Don't claim a fixed number beyond ours.
