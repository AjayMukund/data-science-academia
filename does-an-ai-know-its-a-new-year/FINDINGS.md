# Does an AI know it's a new year? Knowledge cutoff, measured (run 2026-12-22, CPU, our laptop)

Models: GPT-2 large (OpenAI, released 2019; its web text was collected in late 2017), Qwen2.5-0.5B (Alibaba, released
September 2024) and Qwen2.5-0.5B-Instruct (the same model, tuned to chat). `out/results.json`, `out_run.log`.

## 1. "What year is it?" (Qwen2.5-0.5B-Instruct, ten phrasings, greedy)
- "What year is it right now? Answer with just the year." -> **"2023"**
- "What is the current year?" -> "As of my last update in 2023, the current year is 2023."
- "Tell me today's date." -> "Today's date is 2023-10-15."
- 3 of 10 phrasings name a year, and all three say **2023**. 6 decline ("I don't have access to real-time
  information"). "What was the most recent New Year's Day you know of?" -> "...in 2023 was celebrated on January 1st."
- It was released in September 2024. Our video airs 1 January 2027: it is more than three years behind.

## 2. How surprised is each model by each year? (perplexity on Wikipedia's "Events" section, first 6,000 characters)
Perplexity ~ "at each word, how many words is it torn between". Lower = it has read about this.

| Year | GPT-2 large | Qwen2.5-0.5B | GPT-2 / Qwen |
|---|---|---|---|
| 2012 | 11.7 | 10.6 | 1.11 |
| 2015 | 11.9 | 8.8 | 1.35 |
| 2016 | **8.0** | 7.9 | **1.01** |
| 2017 | 10.1 | 9.7 | **1.04** |
| 2018 | 11.7 | 7.8 | 1.51 |
| 2019 | **17.3** | 9.7 | **1.78** |
| 2021 | 16.1 | 8.9 | 1.81 |
| 2023 | 14.5 | 9.6 | 1.51 |
| 2024 | 15.8 | 10.7 | 1.48 |
| 2025 | 18.4 | **13.4** | 1.38 |

- GPT-2: 2012-2017 average **11.0**, 2019-2025 average **15.9**. Its easiest year is 2016 (8.0); 2019 more than doubles
  it (17.3). The gap more than doubles where its reading stopped (late 2017), but it is not a clean wall.
- The ratio column controls for how hard each page is (both models read the same page). **Over all 21 years: 2005-2017
  average 1.26 (range 1.01-1.54), 2018-2025 average 1.59 (range 1.38-1.81).** The gap more than doubles (26% -> 59%), and
  only 98 in a million random splits of the years give a gap this large. It is NOT a clean wall: GPT-2 also trails
  on 2005-2011 (1.26-1.54), so four of the eight later years sit inside the earlier range. Corrected 2026-12-22: an
  earlier version of this file said GPT-2 "falls 50-80% behind from 2018" and quoted only 2016 and 2017 before it.
- Qwen: every year 2005-2024 lies between 7.8 and 11.9 (average 10.0); **2025 is 13.4, its highest** (+34%). 2024 (10.7)
  is NOT unusual: 2005-2011 are as high. Released September 2024, so it cannot have read about 2025.

## 3. Nobel quiz (Qwen2.5-0.5B-Instruct, 26 years x 6 prizes, 2000-2025)
- **5 of 156** right, and all 5 by luck: it repeats the same names whatever the year (Niels Bohr for Physics 26 of 26
  years, Joseph Stiglitz for Economics 25 of 26, Malala Yousafzai for Peace 23 of 26, Richard Henderson for Chemistry
  14 of 26), so it is right only when the year happens to match (Malala 2014, Henderson 2017, Stiglitz and Annan 2001).
  "Oscar Isaac and Zendaya" (actors) are its Literature laureates in 4 of 26 years, 2023-2025 among them.
- It never once says "I don't know". 2025 Literature: "Oscar Isaac and Zendaya won the 2025 Nobel Prize in Literature
  together." (Real: Krasznahorkai.) 2024 Physics: "Niels Bohr and Richard Feynman". (Real: Hopfield, Hinton.)
- Usable only as a picture of confident guessing, not as a measure of the cutoff: a 0.5B model is too small to hold
  these facts for any year.

## Honest limits
- Perplexity on year pages also depends on how each page is written; GPT-2 is also high on 2005-2011 (15-17), so not
  every high value means "after the cutoff". The ratio to Qwen is the cleaner signal.
- One page per year, 6,000 characters each. Two base models. Small models (0.5B, 774M).
- Qwen's own training cutoff is not published as a date; "2023" is what the model says, not a documented fact.
- Wikipedia pages fetched 2026-12-21 (CC BY-SA 4.0); Nobel laureates from the Nobel Prize API (CC0).
