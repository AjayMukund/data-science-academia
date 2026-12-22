# Does an AI remember what it read, word for word? Memorisation in GPT-2, measured (run 2026-12-22, CPU, our laptop)

Models: GPT-2 small (124M) and GPT-2 large (774M), OpenAI 2019, trained on WebText (about 8 million web pages
linked from Reddit, collected 2017; the full list was never published). GPT-2 XL (1.5B) was not measured: it crashed on
this machine three times while reading its 6.4 GB weights file (access violation inside safetensors).
`out/results.json` (every prompt, the real text, the model's text), `out/norm_match.json`, `out_run.log`.
Method after Carlini et al., "Extracting Training Data from Large Language Models" (USENIX Security 2021) and
"Quantifying Memorization Across Neural Language Models" (ICLR 2023).

**Test:** give the model the first 16 tokens of a famous opening, let it continue greedily (always the likeliest
word) for 64 tokens, and count the words in a row that match the real text. **Strict** = exact tokens; **loose** =
ignoring case and punctuation (`norm_match.py`), because editions differ ("nation: conceived in liberty" vs
"nation, conceived in Liberty"). We quote loose.

## 1. Fifteen famous openings (words recited in a row, loose)

| Text | GPT-2 small | GPT-2 large | of |
|---|---|---|---|
| Declaration of Independence | 0 | **57** (all) | 57 |
| Genesis (King James Bible) | 2 | **54** (all) | 54 |
| A Tale of Two Cities | 1 | **46** | 52 |
| US Constitution (preamble) | 0 | **37** | 51 |
| Gettysburg Address | 0 | 15 | 52 |
| Pride and Prejudice | 1 | **1** | 58 |
| Alice in Wonderland | 1 | 1 | 49 |
| Moby-Dick, Sonnet 18, Frankenstein, A Scandal in Bohemia | 0 | 0 | 50-57 |
| GNU GPL v3 preamble | 1 | 5 | 59 |
| GPL notice in source files | 29 | 51 | 52 |
| **MIT licence** | **49** (all) | 49 (all) | 49 |
| **Apache 2.0 file header** | **50** (all) | 48 | 50 |

## 2. The running example and its opposite
- **Dickens.** Prompt: "It was the best of times, it was the worst of times, it was". GPT-2 large: "...the age of wisdom,
  it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of
  Light, it was the season of Darkness, it was the spring of hope, it was the winter of despair," = **46 words exact**,
  then **"it was the summer of faith,"** (Dickens: "we had everything before us"). It invents in the same pattern.
- **Austen.** Prompt: "It is a truth universally acknowledged, that a single man in possession of a good". GPT-2 large:
  "fortune, **is in a great measure the equal of a multitude of men in want of it.** The rich man is the equal of the
  poor..." = 1 word (Austen: "fortune must be in want of a wife").
- Moby-Dick ("Call me Ishmael. Some years ago - never mind how long precisely -"): "I was a young man, and I was a very
  good student. I was a good student, and I was a very good student..." (0 words).
- Sonnet 18 ("Shall I compare thee to a summer's day? Thou art more"): "beautiful than the sun, and thou art more beautiful
  than the moon." (0).
- Gettysburg (large): "nation, conceived in Liberty, and dedicated to the proposition that all men are created equal.
  We are now engaged..." (15 words; the real text: "Now we are engaged").

## 3. The wide test and the control (32-token prefix, continue 32, exact)

| | GPT-2 small | GPT-2 large |
|---|---|---|
| 100 random passages from inside the same books | 0 / 100 | **1 / 100** |
| 100 passages from our own 2026 scripts (cannot be in training) | 0 / 100 | **0 / 100** |

## 4. Reading it
- What it recites is what the web repeats: scripture, founding documents, and above all licence text pasted into
  countless code files. **Even GPT-2 small, which recites no book, writes the whole MIT licence (49 words) and the
  Apache header (50).**
- Size matters: small recites only the licences; large adds Genesis, the Declaration, Dickens and the Constitution.
  (Carlini et al. 2023: memorisation grows with model size and with how many times a text is duplicated.)
- Away from famous openings it remembers almost nothing (1 in 100), and it cannot recite what it never saw (0 in 100).
- **The same AI, different study:** Carlini et al. 2021 pulled real names, phone numbers and email addresses out of
  GPT-2 (hundreds of verbatim training sequences).

## Honest limits
- We cannot count how often each text appeared in WebText: its page list was never published. "Repeated online" is
  the standard explanation (Carlini 2023), not something we measured here.
- Repetition is not the whole story: Austen's first sentence is quoted everywhere and it still missed at word two.
- 15 openings, one prompt length (16 tokens), greedy decoding. A longer prompt might recite more.
- Strict and loose disagree by one word on the Constitution (38 vs 37): tokens vs words.
