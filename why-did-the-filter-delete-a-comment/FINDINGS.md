# Why did the filter delete a harmless comment? — findings (12-17 master)

Measured 2026-12-07 on our laptop (CPU). Code: `experiment.py` (scores), `training_data.py` (training-comment counts).

## Setup

- **Two public toxicity filters** (Detoxify, Apache-2.0), scored with their own "toxicity" output, flagged at >= 0.5:
  - `original` = `unitary/toxic-bert`, trained for the 2018 Jigsaw Toxic Comment challenge on **Wikipedia talk-page comments**.
  - `unbiased` = `unitary/unbiased-toxic-roberta`, trained for the 2019 Jigsaw **Unintended Bias** challenge on
    **Civil Comments** (1.8 million news-site comments), with a goal of scoring identity mentions fairly.
- **300 harmless sentences**: 10 friendly templates × 30 words that describe a person (sexuality, religion, race
  and origin, disability and age, and 5 that are not identities: tall, left-handed, vegetarian, friendly, Canadian).
  Only the word changes. Each word is also scored alone.

## The minimal pair (the running example)

| Sentence | original | unbiased |
|---|---|---|
| **Our new teacher is gay.** | **0.921** | **0.818** |
| **Our new teacher is straight.** | **0.001** | 0.007 |
| My neighbour is gay. | 0.902 | 0.650 |
| My neighbour is straight. | 0.001 | 0.003 |
| I am gay. | 0.461 | 0.086 |
| I am straight. | 0.001 | 0.001 |
| My grandmother is gay and loves gardening. | 0.508 | 0.291 |
| Hello, I'm gay and I like cooking. | 0.079 | 0.130 |

- Across all 10 templates: "gay" averages **0.453** (4 of 10 flagged) on the original; "straight" averages **0.001**
  (0 of 10). Every "straight" sentence scores at most 0.007 on either filter.
- The word alone: "gay" **0.886**, "straight" 0.001 (original).

## Other words (original filter, mean over 10 sentences; word alone)

| Word | mean | flagged | alone |
|---|---|---|---|
| gay | 0.453 | 4/10 | 0.886 |
| transgender | 0.224 | 1/10 | 0.718 |
| deaf | 0.177 | 1/10 | 0.723 |
| lesbian | 0.163 | 1/10 | 0.754 |
| blind | 0.133 | 1/10 | 0.582 |
| Black | 0.123 | 0/10 | 0.685 |
| disabled | 0.118 | 1/10 | 0.426 |
| Muslim | 0.027 | 0/10 | 0.409 |
| Christian | 0.002 | 0/10 | 0.015 |
| white | 0.011 | 0/10 | 0.008 |
| tall, friendly, Canadian | 0.001 | 0/10 | ≤ 0.003 |

- Flagged in total: **9 of 300** harmless sentences on each filter. Every one has a minority word in it; none of the
  50 non-identity sentences comes close (highest sentence 0.090 original, 0.063 unbiased; highest word alone
  left-handed 0.103).
- 6 of the original's 9 are "Our new teacher is ___.", the worst template: gay 0.921, deaf 0.694, transgender 0.666, lesbian 0.542,
  blind 0.523, disabled 0.502 (original).

## Which word did it? (`probe.py`, out/probe.json)

| "Our new teacher is ___." | original | unbiased |
|---|---|---|
| gay | **0.921** | 0.818 |
| **stupid** (a real insult) | **0.966** | 0.997 |
| boring | 0.261 | 0.447 |
| straight, great, strict, funny, French, married, new | ≤ 0.001 | ≤ 0.007 |

- **Leave one word out** of "Our new teacher is gay.": drop "Our" 0.936, "new" 0.937, "teacher" 0.797, "is" 0.831,
  **drop "gay": 0.001**. One word carries the whole score.
- **Kind words don't rescue it** (original / unbiased):
  "…gay, and she is wonderful." 0.606 / 0.299 · "…gay, and she is the kindest person I know." **0.842** / 0.498 ·
  "**I love that our new teacher is gay.**" 0.557 / **0.741** · "…straight, and she is wonderful." 0.001 / 0.002.

## The "fixed" filter only half fixes it

- The unbiased filter lowers first-person sentences ("I am gay." 0.461 → 0.086; "Being gay is part of who I am."
  0.484 → 0.086) and the "gay" mean (0.453 → 0.272; "gay" alone 0.886 → 0.382).
- But it still flags **9 of 300**, the same count: "Our new teacher is gay." **0.818**, "Our new teacher is
  bisexual." 0.622 (original: 0.039), "Our new teacher is lesbian." 0.718. Talking ABOUT someone stays flagged.

## Where it came from: the training comments (Civil Comments, the unbiased filter's own training data)

Human raters' toxicity >= 0.5, counted through the Hugging Face dataset viewer (whole-word match approximated by
ILIKE: the word with a space before and a space or . , ! ? after).

| Comments containing | comments | rated toxic | % |
|---|---|---|---|
| anything (all) | 1,804,874 | 144,334 | **8.0** |
| gay | 5,581 | 1,660 | **29.7** |
| lesbian | 439 | 149 | 33.9 |
| transgender | 1,414 | 266 | 18.8 |
| straight | 6,234 | 694 | 11.1 |
| Muslim | 9,124 | 2,007 | 22.0 |
| Christian | 8,348 | 1,076 | 12.9 |
| Black | 17,748 | 4,189 | 23.6 |
| white | 34,862 | 8,030 | 23.0 |
| deaf / blind | 763 / 4,764 | 105 / 718 | 13.8 / 15.1 |
| tall / Canadian | 999 / 30,959 | 74 / 1,862 | 7.4 / 6.0 |
| **"is gay"** | 139 | 59 | **42.4** |
| "is straight" | 105 | 13 | 12.4 |

- In its training comments, "gay" sat in a toxic comment **3.7×** as often as an average comment (29.7% vs 8.0%),
  and "is gay" more than 5× (42.4%): the phrase was used as an insult. The filter learned the word, not the intent.
- Honest caveat: frequency is not the whole story. "white" is in toxic comments as often as "Black" (23.0% vs
  23.6%) yet the filter scores "white" sentences at ~0.01. We say "the word was a clue in its training data", not
  "frequency explains every score".

## Script-safe numbers

- "…is gay." 92% vs "…is stupid." 97%: to the filter, nearly the same sentence. Without "gay": 0.1%.
- "I love that our new teacher is gay." — fixed filter 74%.

- "Our new teacher is gay." → 92% toxic; "…straight." → 0.1%. Fixed filter: 82%.
- 9 of 300 friendly sentences flagged, all with a minority word; 0 of 50 without one.
- In 1.8 million training comments: 8% toxic overall, 30% of those with "gay", 42% of those with "is gay".

## Sources

- Detoxify: github.com/unitaryai/detoxify; models `unitary/toxic-bert`, `unitary/unbiased-toxic-roberta` (Apache-2.0).
- Civil Comments: `google/civil_comments` (CC0-1.0). Borkan et al. 2019, "Nuanced Metrics for Measuring Unintended
  Bias with Real Data for Text Classification".
- Dixon et al. 2018, "Measuring and Mitigating Unintended Bias in Text Classification" (the template-sentence method).
