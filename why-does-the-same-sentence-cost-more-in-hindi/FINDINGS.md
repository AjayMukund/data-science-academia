# Why does the same sentence cost more in Hindi? Findings (measured 2026-12-03)

`experiment.py` on our laptop (under a minute). Text: FLORES-200 devtest (NLLB Team 2022, CC BY-SA 4.0),
1,012 English sentences from Wikinews, Wikivoyage and Wikibooks, each professionally translated - the
same 1,012 meanings in English, Hindi, Bengali and Tamil. Tokenizers: GPT-2 (2019, Hugging Face),
GPT-4's `cl100k_base` and GPT-4o's `o200k_base` (tiktoken 0.14.0), Qwen2.5 (2024).

## The example (row 796)

"Some festivals have special camping areas for families with young children."

| tokens | English | Hindi | Bengali | Tamil |
|---|---|---|---|---|
| GPT-2 | 12 | 149 | 162 | 256 |
| **GPT-4** | **12** | **95** | **94** | **118** |
| GPT-4o | 12 | 26 | 22 | 27 |
| Qwen2.5 | 12 | 91 | 82 | 99 |

In English GPT-4 cuts it into 12 whole words. In Hindi it cuts below the letter: कुछ ("some") becomes
क + ु + two pieces that are each half of one letter's bytes. GPT-4o's Hindi: कुछ, फ़, ेस्ट, िव, ल, में, छोटे,
बच्चों ... 26 pieces, most of them whole words.

## All 1,012 sentences

| total tokens | English | Hindi | Bengali | Tamil |
|---|---|---|---|---|
| GPT-2 (2019) | 27,044 | 200,483 (**7.41x**) | 258,446 (9.56x) | 420,177 (**15.54x**) |
| **GPT-4 (cl100k)** | 27,182 | 129,364 (**4.76x**) | 157,626 (**5.80x**) | 207,772 (**7.64x**) |
| GPT-4o (o200k) | 26,873 | 42,292 (**1.57x**) | 45,592 (1.70x) | 53,199 (**1.98x**) |
| Qwen2.5 (2024) | 27,621 | 121,973 (4.42x) | 138,814 (5.03x) | 168,828 (6.11x) |

- Tokens per word, GPT-4: English 1.24, Hindi 5.04, Bengali 8.08, Tamil 12.39.
- Per sentence, GPT-4, Hindi vs English: median 4.76x, never under 2.45x, up to 8.93x.
- The same meaning is not longer in letters: English 131,966 characters, Hindi 131,079. In bytes it is:
  English 132,096, Hindi 337,094, Bengali 344,682, Tamil 421,641 (UTF-8 stores each Indian-script
  letter in 3 bytes, each English letter in 1).
- What fits in an 8,000-token budget, in order: GPT-4 English 296 sentences, Hindi 56, Bengali 45,
  Tamil 31. GPT-4o: 300, 186, 168, 146.

## Why

A tokenizer's vocabulary is built from its training text: frequent strings become single tokens. GPT-4's
100,000 tokens were learnt from text that is mostly English, so English words are whole tokens and an
Indian-script word falls apart into letters, and letters into bytes. GPT-4o's 200,000 tokens include far
more non-English text: Hindi drops from 4.76x to 1.57x.

## What this does not show

- Prices: services charge per token, so more tokens cost more on the same per-token price - but we do not
  quote any company's prices.
- Translation quality differs a little per language (the Hindi of row 6 adds a name the English lacks);
  over 1,012 rows this barely moves the totals.
- Whether more tokens make the model answer worse: not measured here.
