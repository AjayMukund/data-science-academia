# Dancing Men (reel 12-10): findings

Corpus: seven Sherlock Holmes books (Gutenberg 244, 2097, 1661, 834, 3289, 2350, 2852), 1,931,005 letters, to learn
English statistics. Test text: The Return of Sherlock Holmes (108), which holds "The Adventure of the Dancing Men" and
was never used for training. Scripts: `experiment.py` (no word breaks), `with_spaces.py` (word breaks given, as
Holmes had them from the flags). Seed 1898. Results: `results.json`, `results_spaces.json`.

## The story (108.txt, ~lines 2905-3010)

- Messages: AM HERE ABE SLANEY · AT ELRIGES · COME ELSIE · NEVER · ELSIE PREPARE TO MEET THY GOD = **62 letters**.
- Holmes: first message 15 symbols, 4 the same -> E. Flags mark word ends. "NEVER" from E's in places 2 and 4 of a
  5-letter reply ("sever, lever, never"). Then ELSIE from context, COME, the name Abe Slaney.
- E in the story's messages: 17 of 62 letters (27%).

## English, counted (seven books)

- E 12.33% (one letter in 8.1), T 9.06, A 8.15, O 7.78, I 6.92, H 6.74, N 6.63, S 6.26, R 5.73, D 4.31.
  Holmes's order "T A O I N S H R D L" matches ours at the top (T A O I), then H and N swap places with N, S.

## Cracking (random substitution key, % of letters right)

| Text | Frequency only (rank-match) | Computer, no word breaks | Computer, word breaks given |
|---|---|---|---|
| The story's 62 letters | 27% | 35% | **61%** |
| 60 random letters (40 trials) | 19% | 36% (0% solved) | 83% (60% solved) |
| 100 letters | 20% | 66% (40% solved) | 99% (**95% solved**) |
| 150 letters | 25% | 92% (85%) | 100% (100%) |
| 200 letters | 24% | 98% (98%) | - |
| 400 letters | 32% | 100% (100%) | - |

"Solved" = at least 95% of letters right. "Computer" = start from the frequency guess, swap pairs of letters while the
text scores more like English by four-letter chunks counted in the seven books; 12-30 restarts.

- The computer's best reading of the story, with word breaks: "IS HERE ICE GAINEY IT EARUDEG LOSE EAGUE NEVER EAGUE
  PREPIRE TO SEET THY DOW" (61%). NEVER, HERE, TO, THY right; names wrong (it never heard of Elsie or Slaney).
- Frequency alone never works: under a third right even at 400 letters.

## Spoken numbers

62 letters · E one letter in eight (8.1) · 12% · computer on Holmes's letters: about six in ten (61%) · 100 letters:
95 in 100 cracked · frequency alone on the story: about one in four (27%).
