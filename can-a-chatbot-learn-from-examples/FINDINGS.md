# Can a chatbot learn a new rule from a few examples? — findings (12-16 master)

Measured 2026-12-07 on our laptop (CPU), `experiment.py`. Qwen2.5-0.5B-Instruct, greedy, chat template.
The weights never change: only the prompt does.

## Setup

- The game: sort a word into one of two groups, animals or foods. 40 unambiguous words each (no chicken, turkey,
  lamb, fish, duck); 20 + 20 held out as **test words**, the other 20 + 20 are the pool examples are drawn from.
- Prompt: `Answer with one word.` then k lines `cat -> animal`, then the test word: `horse ->`.
- k = 0, 1, 2, 4, 8, 16 examples (balanced between the groups for k >= 2), 10 random draws per k, all 40 test
  words in every draw: **400 answers per point** (40 at k = 0).
- Three label sets on the same words: **real** (animal / food), **made-up** (blicket / dax), **swapped** (food / animal).

## 1. With no examples, it doesn't know what game it's in

k = 0, real labels: **0 of 40** right. It treats the arrow as "say a related word":
`cat -> dog`, `dog -> cat`, `mouse -> keyboard`, `camel -> camelCase`, `whale -> dolphin`, `frog -> toad`, `zebra -> zinc`.

## 2. A few examples tell it which game — fast

| examples | 0 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| right, real labels (%) | 0 | 20.8 | 38.8 | **84.2** | **86.5** | 63.8 |

- With **one** example it already guesses the kind of game, in its own words: food test words got "vegetable" 57,
  "fruit" 49 (of 200); animal words got "animal" 64, "fish" 30.
- With **four**: animal words → "animal" **192 of 200**; food words → "food" 145, "fruit" 38, "vegetable" 17.
- More is not always better: at 16 examples it slips to 63.8% (food words called "animal" 59 of 200). Not a
  copy-the-last-example effect: it repeats the last example's label 40% of the time at k = 16 (chance ~50%).

## 3. A rule it couldn't already know: a coin flip

Made-up labels, blicket = animal, dax = food:

| examples | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| says blicket or dax (%) | 1.2 | 0.2 | 59.2 | 72.8 | **96.0** |
| right (%) | 0.5 | 0.0 | 29.5 | 45.5 | **56.5** |

- It learns the FORMAT (by 16 examples, 96% of answers are one of the two new words) but not WHICH is which:
  at 16 examples animal words got blicket **101**, dax **92**; food words got dax 125, blicket 66.
- With 1–2 examples it invents German-looking words: `kugel`, `schwarz`, `schokolade`, `blitz`.

## 4. Swapped labels: it trusts what it already knows over the examples

Real words, labels swapped (cat -> food, apple -> animal):

| examples | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| follows the examples (%) | 10.2 | **11.8** | 33.0 | 50.0 |
| says the true group instead (%) | 16.2 | **54.5** | 52.8 | 49.8 |

- With 4 swapped examples, animal test words still got "animal" **106** times and "food" only 28.
- By 16 it is answering at random between the two (50.0 / 49.8).

## What this means (for the script)

- The examples don't teach it a new fact; they tell it **which game it already knows** to play. Real labels: 84%
  from four examples. A genuinely new rule (blicket/dax): 56.5% after sixteen, barely above a coin flip.
- **Verified** (arXiv 2303.03846; Google Research blog, May 2023): Wei et al. 2023, "Larger language models do
  in-context learning differently": small models ignore flipped labels and rely on what they learned in
  pretraining; the ability to override that with flipped examples emerges with scale (largest models fall well
  below 50% on flipped labels, i.e. they follow them). With made-up labels (foo/bar) small models drop more.
  Our 0.5B result matches the small-model side.
- Not yet verified, do not quote: Min et al. 2022,
  "Rethinking the role of demonstrations": random labels in the examples barely hurt. Pan et al. 2023: "task
  recognition" vs "task learning".
- Honest limit: this is one 0.5-billion-parameter model. A far bigger model may learn blicket/dax; we say so.

## Script-safe numbers

- 0 examples: 0 of 40; `mouse -> keyboard`, `camel -> camelCase`.
- 4 examples: 84% right; animals called "animal" 192 of 200.
- Made-up words after 16 examples: 56.5% (blicket 101 vs dax 92 for animals).
- Swapped after 4: it still says the true group 54.5%, follows the examples 11.8%.

## On-screen prompts (`demo.py`, out/demo.json)

The exact prompts the video shows, run once each: `cat ->` "dog"; `mouse ->` "keyboard"; `camel ->` "camelCase";
`horse ->` "cannon" (zero examples); with `cat -> animal / apple -> food / wolf -> animal / rice -> food` above it,
`horse ->` **"animal"**. (horse is an example-pool word, not one of the 40 test words: this exchange is a demo,
the 400-answer numbers are the measurement.)
