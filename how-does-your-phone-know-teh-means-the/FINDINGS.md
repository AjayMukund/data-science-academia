# Autocorrect: edit distance + word frequency (measured 2026-12-03)

Reproduce: `python experiment.py` then `python breakdown.py` (plain Python; downloads three public files from norvig.com).
Word counts: Peter Norvig's big.txt, 1,105,285 words (29,157 distinct). Real typos: Norvig's spell-testset1 + 2
(from Roger Mitton's Birkbeck spelling error corpus), 670 misspellings. One edit = delete, insert, change, or swap
two neighbouring letters. The corrector: the known word fewest edits away (1 before 2); ties broken by how often it appears.

| Fact | Number |
|---|---|
| strings one edit from "teh" | 182 (incl. "teh" itself) |
| of those, real words in the list | 8: the 80,030 · ten 219 · tea 107 · eh 89 · th 51 · heh 2 · ted 2 · te 1 |
| "the" share of all words | 7.24% |
| real typos 1 edit from the right word | 76.7% |
| ... 2 edits | 19.4% |
| ... 3+ edits | 3.9% |
| typos fixed, distance + frequency | **70.4%** (~7 in 10) |
| fixed when 1 edit away / 2 edits away | 78.4% / 53.1% |
| fixed, distance only (first neighbour alphabetically) | 64.8% |
| misses: right word not in its word list | 8.7% |
| misses: a nearer or commoner word won | 17.5% (12.4 commoner same distance + 5.1 nearer) |
| misses: right word 3+ edits away | 3.4% |
| "futher": father 533 vs further 138 | father wins (3.9x commoner); the typist meant further |
| "wierd": weird 4 vs wired 4 | dead heat; it returned "wired" |
| "semetary" -> secretary 52 (cemetery 2) | miss |
| "thier" -> their 2,955 | fixed |

**Ties are a coin toss.** "wierd" ties weird (4) and wired (4); the pick follows Python's set order, which changes
between runs unless the hash seed is fixed (seeds 0 and 2 gave "weird", 1, 3, 4 and 5 gave "wired"). Both scripts
re-run themselves with PYTHONHASHSEED=1, so the published numbers reproduce exactly: "wierd" -> "wired".
Every other number (70.4%, 182, 8, 76.7% ...) is the same under every seed tested.
