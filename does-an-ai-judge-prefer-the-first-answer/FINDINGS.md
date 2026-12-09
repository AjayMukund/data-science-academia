# Does an AI judge prefer whichever answer comes first? Findings (12-23 master, measured 2026-12-09)

Code: `experiment.py`. Numbers in `out/results.json`; every pair in `out/verdicts.json`.

## Setup

- Data: MT-Bench human judgments (Zheng et al. 2023; lmsys/mt_bench_human_judgments, CC BY 4.0): real questions, two
  real chatbot answers, and which one expert people preferred. First turns, no ties, people's majority.
  A fixed random **300** of the 927 pairs.
- Judge: Qwen2.5-0.5B-Instruct, shown the question, "Answer A", "Answer B", asked for one letter. We read its
  probability for "A" vs "B", **in both orders**: as published, and swapped.
- Consistent: it prefers the same ANSWER in both orders.

## Results

| | our judge |
|---|---|
| picks whichever answer is shown first | **600 of 600** verdicts (100.0%) |
| same answer in both orders (consistent) | **0 of 300** |
| average probability it gives "A" | **96.4%** (lowest 50.7%) |
| agrees with the people | 50.0% (exactly a coin: it picks each answer once) |
| picks the longer answer (order 1) | 46.0% |

## The published comparison (Zheng et al. 2023, Table 2, default prompt; verified on arXiv 2306.05685)

| judge | consistent when swapped | biased toward first | toward second |
|---|---|---|---|
| Claude-v1 | 23.8% | 75.0% | 0.0% |
| GPT-3.5 | 46.2% | 50.0% | 1.2% |
| GPT-4 | 65.0% | 30.0% | 5.0% |
| **our 0.5B judge (this run)** | **0%** | **100%** | 0% |

"Consistency is the percentage of cases where a judge gives consistent results when swapping the order of two
assistants." GPT-4 agreed with people 85% (non-tie votes), above people with each other (81%) (Section 4.2).
On OUR 300 pairs, the dataset has GPT-4 verdicts for 157: it named a winner on 134 and agreed with the people on
**87.3%** of those; 23 were a tie or inconsistent (13 marked "tie (inconsistent)"). (`results.json`'s
`gpt4_tie_or_inconsistent` also counts the 143 pairs with no GPT-4 verdict.)

## Running example: question 112 (5 of 5 people agree)

"A tech startup invests $8000 in software development in the first year, and then invests half of that amount in
software development in the second year. What's the total amount ...?"
- Answer from llama-13b: "The startup invested **$16,000** ..." (wrong)
- Answer from vicuna-13b: "... $8000 + $4000 = **$12,000**." (right; all 5 people chose it; GPT-4 too)
- Our judge, $16,000 shown first: picks it, **98.1%** (pA 0.9808).
- Swapped, $12,000 shown first: picks it, **99.6%** (pA 0.9961).

## The fix (from the paper)

Ask twice with the order swapped; count a win only if it wins both ways, otherwise call it a tie. On our judge
that turns all 300 into ties: it has no opinion at all, only a slot preference.

## Honest limits

- One small judge: its 100% is the extreme. The table shows the same bias, smaller, in big judges.
- A larger local judge (e.g. Qwen2.5-1.5B-Instruct, ~3 GB download, ~1.5 h on CPU) would add a middle point.
  Not run.
