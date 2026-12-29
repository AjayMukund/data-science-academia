# Findings

Score = cosine similarity x 100, inside one decade, averaged over the words present in every decade
(`fixed_lists.py`). Frightening: terrible fearful dreadful horrible awful hideous. Praising: wonderful fantastic great
excellent splendid delightful superb magnificent.

| decade | frightening | praising |
|---|---|---|
| 1830s | 38 | 15 |
| 1900s | 27 | 11 |
| 1930s | 32 | 23 |
| 1950s | 39 | 29 |
| 1970s | 39 | 32 |
| 1980s | 39 | 37 |
| 1990s | 33 | 38 |
| 2000s | 32 | 38 |

- Among the closest words. 1830s: startling, hideous, appalling. 1930s: blast, blizzard, explosions. 2000s: joyful, phenomenal, comedian, seinfeld.
- Controls: "mother" stays beside "father" and "river" beside "lake" in both the 1830s and the 2000s.
- Use `fixed_lists.py` for the scores. `terrific.py` prints scores too, but its word lists change between decades, which
  moves the switch to the 1980s: a comparison list has to stay fixed.

Limits: the closest-word lists are noisy, the lead after the switch is small (5 to 6 points), its date depends on the
words chosen, and this shows when print tipped over, not who said it first. We did not train the vectors.
