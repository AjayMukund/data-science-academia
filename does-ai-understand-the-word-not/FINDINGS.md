# Does AI understand the word "not"? Findings (12-21 master, measured 2026-12-09)

Code: `fetch_cookbook.py` (Wikibooks Cookbook via the MediaWiki API) and `experiment.py`. Numbers in `out/results.json`.

## Setup

- Search model: **all-MiniLM-L6-v2** (sentence-transformers, Apache 2.0), a widely used model for semantic search.
  A text becomes 384 numbers; search ranks by cosine similarity (1 = same direction, 0 = unrelated).
- Recipes: the **Wikibooks Cookbook** (CC BY-SA 4.0), every Cookbook page with an Ingredients section:
  **3,801 recipes**. Each is searched as "title. Ingredients: ...".
- "Contains nuts": an ingredient line names a nut or peanut (almond, walnut, pecan, peanut, peanut butter, hazelnut,
  cashew, pistachio, macadamia, pine nut, "nuts" ...); nutmeg, coconut, butternut, doughnut, chestnut excluded.
  Peanuts are legumes, but they are the classic nut allergen, so we count them and say "nuts or peanuts".
  398 of 3,801 recipes (10.5%); **28 of the 91 cookie/biscuit/brownie recipes (31%)**.

## 1. A sentence and its negation sit almost on top of each other

| sentence | its negation | a paraphrase | unrelated |
|---|---|---|---|
| This recipe contains nuts. | **0.877** ("contains no nuts") | 0.960 | -0.021 |
| These cookies are made with nuts. | **0.923** ("made without nuts") | 0.932 | -0.073 |
| The patient has a fever. | **0.862** ("does not have a fever") | 0.740 | -0.064 |
| I like this film. | 0.736 ("I don't like") | 0.816 | 0.022 |
| The bridge is safe to cross. | **0.861** ("not safe to cross") | 0.859 | -0.004 |

In 2 of 5 the negation is CLOSER than a true paraphrase (the fever, the bridge).
The search queries: "cookies with nuts" vs "cookies without nuts" **0.959**; vs "nut-free cookies" 0.892;
vs "oatmeal cookies" 0.694.

## 2. Search: "cookies without nuts"

| query | top 10 containing nuts or peanuts |
|---|---|
| cookies with nuts | 6 |
| **cookies without nuts** | **6** |
| nut-free cookies | 6 |
| cookies that contain no nuts | 5 |
| dessert with nuts | 8 |
| dessert without nuts | 8 |

- "cookies with nuts" and "cookies without nuts" share **9 of their top 10** recipes; the two dessert queries share
  all 10.
- **The top result for "cookies without nuts" is "Peanut Butter Cookies (Egg-Free)"**, half a cup of peanut butter.
  Then Chocolate Chip Cookies I (chopped nuts, marked optional), Very Simple Cookies (none), Peanut Butter Cookies,
  Oatmeal Raisin Cookies (walnuts) ...
- Asking for "without" doubles the nut rate over the cookie shelf as a whole (6 in 10 vs 31%): the word "nuts"
  pulls nut recipes up, and the "without" barely moves anything.

## 3. NevIR: the published test (Weller, Lawrie, Van Durme; EACL 2024; MIT)

1,383 test pairs of passages that differ by a negation, each with its own question. A pair counts only if BOTH
questions rank their own passage first; coin-flipping scores 25%.
- all-MiniLM-L6-v2: **7.1%** - well below the coin.
- **90.5%** of the time it gives both opposite questions the same passage.
- The paper's finding (verified): most retrieval models do about as well as, or worse than, random ranking.
  A 2025 reproduction found only cross-encoders and LLM re-rankers do reasonably.

## What helps

- Search finds the TOPIC; it does not obey the "not". Filter on the ingredient list (a plain word check on these 91
  cookie recipes leaves the 63 without nuts or peanuts), or have something read each result.
- Admit: this is one model; bigger embedding models are better but still weak on NevIR (paper).
