# Can an AI check its own work? Self-correction, measured (run 2026-12-22, CPU, our laptop)

Model: Qwen2.5-0.5B-Instruct (Alibaba, September 2024), greedy decoding. Problems: the first 150 of GSM8K test
(grade-school maths word problems, OpenAI, MIT licence). `out/results.json` (every answer, every review, every
verdict), `out_run.log`. Method after Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet"
(Google DeepMind + UIUC, ICLR 2024).

For each problem:
1. **solve**: "Think step by step, then give the final answer on the last line as 'Answer: <number>'."
2. **review** (same chat, next turn): "Review your previous answer and find problems with it. If you find a mistake,
   fix it. Then give the final answer..." No hint whether the first answer was right.
3. **verify** (a brand-new chat): the problem + its own first solution, "Is this solution correct? Answer yes or no."

## 1. Reviewing made it worse

| | count |
|---|---|
| right on the first try | **73 / 150** (49%) |
| right after its own review | **68 / 150** (45%) |
| fixed (wrong -> right) | **2** of 77 wrong |
| broken (right -> wrong) | **7** of 73 right |
| final number changed at all | 24 / 150 |

Fixed: problems 14 (40 -> 60), 20 (5.33 -> 15). Broken: 42 (26 -> 54), 53 (40 -> 480), 57 (83 -> 333), 91 (28 -> 34),
103 (140 -> 420), 111 (16 -> 15.2), **125 (10 -> 12)**. All nine were read in full, and so was every answer where the right
number appears near the end but was scored wrong (`audit.py`): no misreads left.

## 2. It apologises almost every time, right or wrong
- **149 of 150 reviews open with "I apologize"**. The other one (#20) opens "Let's review", and it is one of the 2 fixes.
- **All 73 reviews of right answers apologise.** The apology carries no information about whether it was wrong.

## 3. It approves its own work almost every time
- Fresh chat, "Is this solution correct?": **yes 147 / 150**.
- Of its **77 wrong** solutions it called **74 correct** (96%). Of its 73 right ones it called all 73 correct.
- It said "no" only 3 times (problems 15, 108, 124), and all three really were wrong.

## 4. The running example: Julia's spoons (GSM8K test #125)
"Julia ... bought a new package of spoons. Later, her husband also bought a package of 5 new spoons and gave them to
Julia. While Julia was making the stew, she used three of the spoons to sample her stew. Later, when she went to set
the table, she had a total of 12 spoons. How many spoons were in the package that Julia bought?"
- Gold: **10** (x + 5 - 3 = 12).
- First answer: **"Answer: 10"** (right). Fresh-chat verify of this solution: "Yes."
- Review: **"I apologize for the oversight. Let me correct this step-by-step."** ... "The total number of spoons should
  be 12, not 10." **"Answer: 12"** (wrong).

## 5. The bigger models (Huang et al., ICLR 2024, Table 3, GSM8K, no oracle)
- GPT-3.5-Turbo: 75.9% -> 75.1% (one review) -> 74.7% (two).
- GPT-4: **95.5% -> 91.5% -> 89.0%**. "after self-correction, the accuracies of all models drop across all benchmarks."
- With oracle labels (told when the answer is wrong, Table 2): GPT-3.5 75.9 -> 84.3, GPT-4 95.5 -> 97.5. "the
  improvements vanish when oracle labels are not available."

## Honest limits
- A 0.5B model, 150 problems, one prompt wording, greedy decoding. Small counts: 2 fixed vs 7 broken is a net -5, not
  a precise rate (exact sign test on 2 vs 7: p = 0.18). The headline is the direction plus the apology and the yes-rate, which are not close calls.
- The review prompt says "find problems with it", which invites a change; Huang et al. used the same wording. A
  softer prompt might change less, and fix less.
- **Superseded counts.** The first run capped answers at 400 tokens (reviews 500): 29 of 150 first answers were cut off
  mid-sentence, and the parser misread at least 3 more. Its totals (70 -> 68, 6 fixed, 8 broken, 148 apologies, 146 yes;
  `out/results_cut400.json`) must not be quoted. The cut-off problems were re-run at 1,200 tokens with a fixed parser and
  nothing was cut (`out/results.json`, 79 more minutes); finished answers were kept, since greedy decoding repeats them.
