# Does a chatbot actually read the middle of a long document? Findings (measured 2026-12-05)

Code: `experiment.py`. Outputs: `out/answers.json`, `out/results.json`.

## Setup
- **Data:** the multi-document question set released with Liu et al., "Lost in the Middle: How Language Models Use Long
  Contexts" (TACL 2023; github.com/nelson-liu/lost-in-the-middle, `qa_data/20_total_documents`). Real Google search
  questions (NaturalQuestions-Open), each with **20** Wikipedia passages, exactly one of which holds the answer. The five
  files hold the same questions with the answer passage moved to position 1, 5, 10, 15 or 20. We used the first
  **100** questions. Each prompt averages **3,058** tokens (about 2,000 words).
- **Model:** Qwen2.5-0.5B-Instruct, greedy decoding, the paper's prompt ("Write a high-quality answer for the given
  question using only the provided search results ..."), up to 100 new tokens, on our laptop's CPU.
- **Scoring:** the paper's: right if one of the accepted answers appears in the reply (after lower-casing and dropping
  punctuation and articles). Also asked with no passages at all (closed book).
- First run capped replies at 48 tokens; 199 of 340 wrong replies stopped mid-sentence. Greedy decoding is
  deterministic, so the wrong replies that hit the cap were re-asked with 100 tokens (314 of 600): this equals running
  every question at 100 tokens.

## Result: right of 100, by where the answer passage sits (`out/results.json`)
| Answer passage at | 1 | 5 | 10 | 15 | 20 | no passages |
|---|---|---|---|---|---|---|
| Right | **41** | 22 | **21** | 25 | 26 | 10 |
- A U shape, as in the paper: best when the answer comes first, worst in the middle (about half as often), a little
  better at the end. Position 1 vs position 10: **41 vs 21**.
- With the answer in the middle it still does twice as well as with no passages at all (21 vs 10): it uses the
  middle, just much less than the start.

## Result 2: where it looks (`attention.py`, `out/attention.json`, first 30 questions)
The attention of the last prompt token (the moment before it answers), averaged over all 24 layers and 14 heads, summed
over each passage's tokens. Answer passage at position 1, 10 and 20; 30 questions each.
| Passage slot | 1 | 2 | 3-17 (each) | 18 | 19 | 20 |
|---|---|---|---|---|---|---|
| Share of attention (mean of the three runs) | **2.8%** | 1.3% | **0.5-0.8%** | 0.9% | 1.3% | **2.5%** |
- A U in where it looks, whatever the pages say: the first page gets about five times a middle page's share.
- The answer passage: **2.9%** of the attention when first, **0.66%** when tenth, **2.9%** when last. In the middle it
  gets barely more than the middle pages around it (about 0.5-0.7%): it looks by position first, content second.
- The rest: the question gets about 21%, the instructions 3%, all 20 passages together 18%; the remainder goes to the
  chat template's opening tokens.

## The running example: question 30
"What is the corporate tax rate in Great Britain?" The answer passage says **20%** (the 2017-era Wikipedia text).
| Answer passage at | 1 | 5 | 10 | 15 | 20 | no passages |
|---|---|---|---|---|---|---|
| The model's answer | **20%** (right) | 12.5% | 22% | **20%** (right) | 35% | "varies depending on ..." |
- The same 20 passages and the same question; only the order changed.
- Backup example, question 34: "What was the city of Beijing previously known as?" "Peking" only when the answer passage is
  first; at 5, 10, 15 and 20 it says "Yanjing".

## Scoring limits
- The strict match misses some right answers: question 81 (Downton Abbey's final season) at position 15 says "Season 6",
  but the accepted answers are "the sixth" / "sixth". This undercounts every position alike; it is the paper's metric,
  so our curve is comparable with theirs.

## The published study (Liu et al., TACL 2023; arXiv 2307.03172, read 2026-12-05 from arxiv.org/abs and html v3)
- Same data, larger models: accuracy highest with the answer at the start or end, lowest in the middle.
- Verbatim (Introduction): "when relevant information is placed in the middle of its input context, GPT-3.5-Turbo's
  performance on the multi-document question task is lower than its performance when predicting without any documents
  (i.e., the closed-book setting; 56.1%)."
- GPT-3.5-Turbo closed-book **56.1%** (Table 1). Per-position percentages NOT verified (Table 6 not read verbatim):
  do not use them on screen.
- Our tiny model differs here: its middle (21) stays above its closed book (10).

## Limits
- One small model, 100 questions. Newer long-context models are trained to reduce this, and the size of the dip
  differs by model.
