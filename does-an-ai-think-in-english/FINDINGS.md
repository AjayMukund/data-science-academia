# Does an AI think in English, even when it speaks French? The logit lens (measured 2026-12-21)

Reproduce: `python experiment.py --models <hf cache>` (about 3 minutes on CPU). Raw: `out/results.json`
(per word: the top token and the English / target probabilities at every layer).

## Setup

- Model: Qwen2.5-0.5B (base), 24 layers. Trained mostly on English and Chinese text.
- Task: translate a French noun into Chinese, after five worked pairs (maison/房子, verre/玻璃, chemise/衬衫,
  oreille/耳朵, plage/海滩). English never appears in the prompt.
- Logit lens: at each layer, the hidden state at the last position goes through the model's final norm and output
  layer, as if the model had to answer from there. We read the probability of the Chinese answer's first token and
  of the English word's first token (any of: school, " school", School, " School").
- 60 everyday nouns, cognates left out (table, train, musique, rivière...). Second run: Chinese -> French.

## Numbers (French -> Chinese)

- Final answers right: **49 of 60**.
- Layers 1-16: the lens shows junk (code fragments, rare characters) for every word: the answer isn't readable yet.
- Mean probability by layer, 19 to 24:

| layer | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|
| English word | 0.4% | 1.5% | 8.6% | **11.5%** | 5.9% | 0.0% |
| Chinese answer | 0.2% | 0.9% | 13.3% | 19.8% | 35.9% | 46.1% |

- **English surfaces clearly (above 20% at some layer) for 14 of 60 words**; for 13 of the 49 it got right.
  At layer 21, English is above 5% and ahead of the Chinese for 15 words.
- At the last layer English is gone (0.0% average): the model never says it.

### The running example: école -> 学校 (school)

| layer | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 |
|---|---|---|---|---|---|---|---|---|
| top guess | junk | junk | school | school | school | school | school | **学校** |
| P(school) | 4% | 3% | 14% | 41% | **80%** | **82%** | 59% | 0% |
| P(学校) | 0% | 0% | 0% | 1% | 3% | 3% | 22% | **88%** |

Other clear cases: neige -> "snow" 80% at layer 21, then 雪; sucre -> " sugar" 65%, then 糖; cœur -> " heart" 50%,
then 心; ami -> "FRIEND"/"friend" for four layers, then 朋友; vin -> " wine", then 酒.

## Numbers (Chinese -> French)

- The model is weak at French: 16 of 60 final answers right.
- At layer 21, English is above 5% and ahead of the French for **31 of 60** words; at the last layer, 3.
  Examples: 夜晚 -> " night" 89% at layer 21 (then 夜; it never reached "nuit"); 月亮 -> " moon" at layer 23,
  then "l(une)"; 森林 -> " forest" 51%, then "for(êt)".

## Honest limits

- "Thinks in English" is a picture, not a proof: the logit lens reads each layer with the LAST layer's decoder,
  which is a rough reading of the middle layers. Wendler et al. (2024) found English much more clearly in Llama-2
  (trained mostly on English); Qwen is trained heavily on Chinese too, and here English shows up for about one
  word in four (French -> Chinese) to one in two (Chinese -> French), not for every word.
- One small model, 60 nouns, one prompt format.
