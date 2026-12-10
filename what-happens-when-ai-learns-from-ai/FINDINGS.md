# Model collapse: what does an AI lose when it learns from AI? (measured 2026-12-09)

Reproduce: `python experiment.py --data <folder with train.parquet and test.parquet> --tokens 80000 --gens 5` (CPU, ~2 h 4 min on our laptop).
Raw numbers: `out/results.json`; every training text: `out/corpus_<g>.txt`; log: `run.log`.

## Setup

- Model: GPT-2 small (124M parameters, pretrained by OpenAI), fine-tuned fresh at every generation.
- Real text: WikiText-2 (Wikipedia articles, CC BY-SA 3.0), the first 80,000 tokens of the train split = **58,667 words**.
- Generation 0 studies the real text. It then writes a new corpus the same size (625 blocks of 128 tokens, each
  prompted with the first 16 tokens of a block of the text it studied). Generation 1 is a fresh GPT-2 fine-tuned
  on that writing only; and so on. `corpus_g` is the text generation g studied: corpus_0 is real, corpus_1..5
  were written by generations 0..4.
- So "after five rounds" = corpus_5, the fifth AI-written text; generation 5 studied only that.
- Score on real writing: perplexity on 29,952 tokens of held-out WikiText-2 test text (pages none of them saw).
  Plain words: "at each word, how many words is it torn between?" Lower is better.

## Numbers

| Generation | Studied | Perplexity on real writing | Rare words still present (of 1,159) |
|---|---|---|---|
| untuned GPT-2 | - | 63.73 | - |
| 0 | real Wikipedia | **40.49** | 1,159 |
| 1 | gen 0's writing | 45.60 | 933 |
| 2 | gen 1's writing | 49.30 | 801 |
| 3 | gen 2's writing | 53.22 | 790 |
| 4 | gen 3's writing | 57.90 | 772 |
| 5 | gen 4's writing | **61.15** | 773 |

- Perplexity on real writing rose **40.5 -> 61.2 = 1.51x** ("half again as confused"). Every round worse; no plateau yet.
- **Rare words:** the fixed list = every word of 6+ letters used 3-5 times in the real text (1,159 words).
  - After one round of AI writing: 933 present, **226 gone**.
  - After five rounds: 773 present, **386 gone = 33.3%, one in three**.
  - **127** were gone in the first round and never came back in any later round.
- Example trajectories (count in corpus_0..5):
  - barracks 5, 0, 0, 0, 0, 0
  - Tunisia 3, 0, 0, 0, 0, 0
  - ironclads 3, 0, 0, 0, 0, 0
  - percentage 3, 0, 0, 0, 0, 0
  - **gunboat 4, 2, 0, 0, 0, 0**
  - flintlock 5, 1, 0, 0, 0, 0
- Same opening, same random seed, "The castle was built in the...":
  - gen 0: "...course of intercession soon after **Novi Sad**." (Novi Sad: a real city in Serbia)
  - gen 4: "...course of intercession soon after **Novakovsky's preambagionation ceremony**" ("preambagionation" is not a word; appears in no corpus)
  - gen 5: "...course of intercession soon after **Novak Musaasscha was elected from the North Caucasus Legislature**." (no such person; appears in no corpus)

## What we did NOT see (honest limits)

- No repetition: repeated 4-word phrases fell (4.9% -> 0.2%) and the share of the 100 most common words fell
  (45.5% -> 34.5%). Five rounds shows the EARLY stage (tails lost, drift), not the late stage (repeating nonsense).
- Distinct words ROSE (8,772 -> 13,764). Most of the new words are ordinary English the pretrained GPT-2 already
  knew but the 58,667-word sample lacked: do NOT present this as "invented words".
- One small model, five rounds, ~60k words, one seed. Scale and speed at frontier size: unknown.

## From the literature (not measured by us)

- Shumailov et al., "AI models collapse when trained on recursively generated data", Nature 631, 755-759 (2024).
  OPT-125m fine-tuned on WikiText-2, chained the same way. The tails of the distribution disappear first;
  by generation 9 a text about church architecture had turned into a list of jackrabbits.
  Keeping 10% of the original human data in every round left only minor degradation.
