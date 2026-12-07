# Data Science Academia — the code behind the videos

Every number in our explainers comes from an experiment we actually ran.
This repository is those experiments, so you can run them yourself, change
them, and check our work.

Everything is plain Python and NumPy — no PyTorch, no GPU. Each folder
downloads its own data from the original source the first time you run it.

```bash
pip install -r requirements.txt
cd what-is-machine-learning
python experiment.py
```

| Folder | Video | What you can run |
|---|---|---|
| [`what-is-machine-learning`](what-is-machine-learning) | What machine learning actually is | Hand-written spam rules vs a filter that learns from 4,459 real text messages |
| [`one-penguin-two-questions`](one-penguin-two-questions) | One penguin, two questions | Regression vs classification on 344 real penguins |
| [`can-a-computer-sort-penguins`](can-a-computer-sort-penguins) | Can a computer sort penguins it was never told about? | k-means finds the species with no labels, and three ways it goes wrong |
| [`what-does-cleaning-data-do`](what-does-cleaning-data-do) | What does cleaning data actually do? | Titanic: delete the blanks and survival reads 67%; read them and the model reaches 83% |
| [`women-and-children-first`](women-and-children-first) | Was it really "women and children first"? | Exploratory data analysis: split by sex, age, class, then class x group |
| [`never-grade-on-the-homework`](never-grade-on-the-homework) | Never grade on the homework | A memoriser scores 0 g on the penguins it learned from and misses new ones by 379 g |
| [`one-wrong-row`](one-wrong-row) | One wrong row | One typed extra zero bends a regression line from 49 to 35 g/mm |
| [`the-model-trusted-dice`](the-model-trusted-dice) | The model trusted dice (L1 vs L2) | Hide random noise among real inputs: L1 sets it to exactly zero, L2 never does |
| [`did-money-buy-a-lifeboat`](did-money-buy-a-lifeboat) | Did money buy a lifeboat? | Correlation vs causation: Titanic fare, class, sex, and fare per person |
| [`why-is-a-list-so-slow`](why-is-a-list-so-slow) | Why is a list so slow? | 1,000 lookups in a million: a list walks, a dictionary jumps (timed) |
| [`the-survey-that-only-reached-survivors`](the-survey-that-only-reached-survivors) | The survey that only reached survivors | Sampling bias: 342 survivors vs 1,000 random samples of 100 |
| [`same-average-different-penguins`](same-average-different-penguins) | Same average, different penguins | Standard deviation: two groups both average 4.7 kg, one spread 2.8x wider |
| [`king-minus-man-plus-woman`](king-minus-man-plus-woman) | King minus man plus woman equals... king? | The famous word-vector demo over all 400,000 GloVe words, with and without the hidden step |
| [`two-questions-decision-tree`](two-questions-decision-tree) | Two questions to name a penguin | A decision tree from scratch: how it picks its questions, and why depth 2 does almost all the work |
| [`why-accuracy-lies`](why-accuracy-lies) | Right 99.5% of the time, never warned once | Why accuracy lies: 26 years of California earthquakes; "always no" is 99.5% accurate and warns of none of 48 big-quake days |
| [`a-mile-in-no-time`](a-mile-in-no-time) | A mile in no time by 2562? | Extrapolation: a straight line through 32 mile world records, the 1954 line that called 1999, and 27 years without a record |
| [`two-numbers-481-sons`](two-numbers-481-sons) | Two numbers, 481 sons | The bell curve on Galton's 1880s family heights: two numbers predict 70 sons over six foot (83 counted), and a mixed group breaks it |
| [`never-off-by-a-dollar`](never-off-by-a-dollar) | Never off by a dollar | Data leakage on 2,925 Ames house sales: a price-per-foot column gives $0 errors in testing and $21,200 on sale day |
| [`where-do-you-draw-the-line`](where-do-you-draw-the-line) | Where do you draw the line? | Classification thresholds on 569 Wisconsin biopsies: 10 missed at 0.5, and 231 healthy flagged to catch every cancer |
| [`nine-numbers-find-every-crater`](nine-numbers-find-every-crater) | Nine numbers find every crater | Convolution: one 3x3 edge grid slid over NASA's Moon, worked out on real pixels |
| [`does-rain-empty-the-bike-racks`](does-rain-empty-the-bike-racks) | Does rain empty Seoul's bike racks? | Group-by in pandas on a year of Seoul's bikes: 766 vs 167 an hour, and a morning-evening flip in the rain |
| [`seven-measurements-two-ideas`](seven-measurements-two-ideas) | Seven measurements, two ideas | PCA on 210 wheat grains: size holds 72% of the spread, shape 17%, and two numbers name 195 of 210 |
| [`etl-pipeline`](etl-pipeline) | The screen that lied | A real extract-transform-load pipeline into SQLite; rename one column and it loads 0 women without an error, until two checks stop it |
| [`the-page-that-lost-the-day`](the-page-that-lost-the-day) | The page that lost the day | Big data on one laptop: 151.6 M Wikipedia pageview lines, too big to hold, streamed in 2:22, map-reduce on 8 workers in 53 s |
| [`do-new-yorkers-tip-13-or-22`](do-new-yorkers-tip-13-or-22) | Do New Yorkers tip 13% or 22%? | Python for data: 3.3 M NYC taxi trips in pandas; cash tips are never recorded, card riders tip 21.9% |
| [`is-the-difference-real`](is-the-difference-real) | Is the difference real? | A/B testing with shuffles, no formulas: a real 64,000-customer email experiment; 27 of 100,000 shuffles match the gap |
| [`how-do-you-know-your-model-works`](how-do-you-know-your-model-works) | How do you know your model works? | Cross-validation: one penguin model scores 88-100% depending on the test split; 5-fold CV 96.8% |
| [`does-red-mean-poisonous`](does-red-mean-poisonous) | Does red mean poisonous? | A decision tree on 8,124 field-guide mushrooms tries all 116 questions; smell beats colour, and a perfect test score turns out to be near-twins |
| [`when-will-old-faithful-erupt`](when-will-old-faithful-erupt) | When will Old Faithful erupt? | Linear regression from scratch on 272 eruptions: squared misses, gradient descent, a test, and two clumps that two plain guesses fit better |
| [`could-the-numbers-have-warned-them`](could-the-numbers-have-warned-them) | Could the numbers have warned them? | Logistic regression on the 23 shuttle flights before Challenger: no pattern in the damaged flights alone, 99.96% at 31°F with all of them |
| [`why-does-ai-make-things-up`](why-does-ai-make-things-up) | Why does AI make things up? | GPT-2 in NumPy asked the capital of 50 real and 50 invented countries: it answers every invented one, and its confidence only partly gives it away |
| [`can-you-just-hand-it-the-news`](can-you-just-hand-it-the-news) | Can you just hand an AI the news? (RAG) | A 2024 chat model and a small search model in NumPy, 12 questions about 2025-26: 0 right alone, 5 with a Wikipedia library, and 88% sure of the wrong answer when handed last time's page |
| [`why-doesnt-a-long-chat-take-forever`](why-doesnt-a-long-chat-take-forever) | Why doesn't a long chat take forever? (KV cache) | A chat model in NumPy through one real 48-message chat: 21 s per token re-reading vs 0.33 s with the KV cache, 12 KB of notes per token, and an invented dog's name when the first message is dropped |
| [`why-does-a-chatbot-answer-you`](why-does-a-chatbot-answer-you) | Why does a chatbot answer you? (fine-tuning) | A base model and its tuned twin in NumPy: 8 vs 20 of 20 capitals answered, and the tuned one agrees with 20 of 20 wrong claims while knowing better |
| [`how-does-a-big-ai-fit-on-a-laptop`](how-does-a-big-ai-fit-on-a-laptop) | How does a big AI fit on a laptop? (quantization) | A chat model rounded to 8, 4, 3 and 2 bits: 45, 44, 38, then 0 of 50 capitals, and "8.8.8.8" |
| [`why-does-an-ai-get-maths-right-when-it-shows-its-working`](why-does-an-ai-get-maths-right-when-it-shows-its-working) | Why does an AI get maths right when it shows its working? (reasoning) | A chat model on 50 GSM8K problems: 2 right answering at once, 20 step by step, for about 31x the time; and one tidy, wrong solution |
| [`why-do-many-trees-beat-one`](why-do-many-trees-beat-one) | Why do many trees beat one? (random forests) | One decision tree and a forest of 100 in plain NumPy on the Titanic list: 77% vs 82% on new passengers, the forest better in 20 of 20 splits |
| [`give-an-ai-a-calculator`](give-an-ai-a-calculator) | Give an AI a calculator (tool use) | A chat model writes Python for 50 maths problems and we run it: 20 right, as many as step by step, but different ones; when both agree, 14 of 17 right |
| [`how-does-it-know-what-youll-love-next`](how-does-it-know-what-youll-love-next) | How does it know what you'll love next? (recommenders) | Readers like you vs a bestseller list on 6 million Goodreads ratings: the hidden favourite found for 627 of 9,930 readers instead of 297 |
| [`most-of-this-ai-is-asleep`](most-of-this-ai-is-asleep) | Most of this AI is asleep (mixture of experts) | A mixture-of-experts model in plain NumPy: 32% of its numbers per word; 8 experts 255 right, all 32 only 126; one expert takes 96% of the French |
| [`how-does-britain-know-how-much-power-it-needs`](how-does-britain-know-how-much-power-it-needs) | How does Britain know how much power it needs tomorrow? (forecasting) | Day-ahead forecasts of Britain's demand on 670 days: same as yesterday 1.86 GW off, with weekday and weather 1.51; bank holidays break it |
| [`how-does-ai-draw-a-picture-from-static`](how-does-ai-draw-a-picture-from-static) | How does AI draw a picture from static? (diffusion) | Stable Diffusion 1.5 driven step by step on a CPU: its guess matches the final picture at 0.28 after step 1, 0.97 after step 20; "red" to "blue" turns the wall blue too |
| [`how-does-a-computer-read-your-handwriting`](how-does-a-computer-read-your-handwriting) | How does a computer read your handwriting? (neural networks) | A 784-64-10 network in plain NumPy: 97.3% on MNIST after 3 seconds of training; ten pixels take an open 4 from 98.6% to 46% |
| [`can-a-computer-tell-if-ai-wrote-this`](can-a-computer-tell-if-ai-wrote-this) | Can a computer tell if AI wrote this? (AI detectors) | GPT-2 perplexity catches 47 of 50 AI paragraphs, flags 2 of 50 human ones, calls the Declaration of Independence AI, and misses 47 of 50 at temperature 1.0 |
| [`could-1000-trees-have-told-new-york`](could-1000-trees-have-told-new-york) | Could 1,000 trees have told New York the answer? (margin of error) | NYC's 683,788-tree census, sampled 10,000 times: 1,000 random trees land within ±2.6 points; 1,000 from one seaside neighbourhood miss by 25 |
| [`are-more-babies-born-on-a-full-moon`](are-more-babies-born-on-a-full-moon) | Are more babies born on a full moon? (significance testing) | 62 million US births against 175 full moons: +0.16%, p = 0.51; every Friday the 13th falls below, −6.24% |
| [`can-a-web-page-hijack-your-ai`](can-a-web-page-hijack-your-ai) | Can a web page hijack your AI? (prompt injection) | One hidden line in 50 Wikipedia pages: a small chatbot says the landmark is closed in 36; a warning prompt still leaves 37 |
| [`how-does-a-model-learn-from-its-mistakes`](how-does-a-model-learn-from-its-mistakes) | How does a model learn from its mistakes? (gradient boosting) | Boosting in plain NumPy on California house prices: $92,511 off by guessing the average, $29,767 after 1,000 small trees |
| [`how-does-ai-turn-your-voice-into-text`](how-does-ai-turn-your-voice-into-text) | How does AI turn your voice into text? (speech recognition) | Whisper-small: 3.28% of words wrong on 200 LibriSpeech readings; "wreck a nice beach" heard as "recognize speech"; silence comes out as "you" |
| [`how-does-an-ai-know-whats-in-a-photo`](how-does-an-ai-know-whats-in-a-photo) | How does an AI know what's in a photo? (CLIP) | Zero-shot CLIP on 3,669 pet photos: 87.5% across 37 breeds from one sentence each; a card reading "pomeranian" turns a Shiba Inu into a Pomeranian |
| [`why-does-the-ai-see-a-toaster`](why-does-the-ai-see-a-toaster) | Why does the AI see a toaster? (adversarial examples) | CLIP calls a Shiba Inu 99.8% Shiba Inu; move every colour value by at most 2 of 255 and it says toaster at 100%; an aimed change of 1 level fools it on 200 of 200 photos, random noise on 1 |
| [`how-does-an-app-name-a-song`](how-does-an-app-name-a-song) | How does an app name a song from 3 seconds in a noisy cafe? (audio fingerprinting) | Wang's 2003 method from scratch on 219 songs: with cafe chatter as loud as the music, 3 seconds finds 197 of 219; the same song 2% faster, 1 |
| [`can-you-hide-a-signature-in-ai-text`](can-you-hide-a-signature-in-ai-text) | Can you hide a secret signature inside AI text? (watermarking) | A green-list watermark on Qwen2.5-0.5B: 46 of 50 marked paragraphs caught, 0 of 50 human ones flagged; reworded, 34 of 50 escape |
| [`the-treatment-that-wins-every-group`](the-treatment-that-wins-every-group) | The treatment that wins every group but loses overall (Simpson's paradox) | Kidney stones: open surgery 78% vs keyhole 83% overall, yet ahead for small stones (93 vs 87) and large (73 vs 69); on the same patients, 83.3 vs 77.9 |
| [`how-does-an-ai-teach-itself-a-game`](how-does-an-ai-teach-itself-a-game) | How does an AI teach itself a game no one explained? (reinforcement learning) | Cart-pole and REINFORCE from scratch in numpy: all 20 learners balance the full 10 s after 161 games (median); in 60-second games they drive off the track in 369 of 700, because the score stopped at 10 s |
| [`can-ai-hear-sarcasm`](can-ai-hear-sarcasm) | "Oh great, another Monday": can AI hear sarcasm? (sentiment analysis) | A review model calls the Monday line 99.8% positive; 26 of 40 sarcastic lines come out positive; a sarcasm model at 77.7% on headlines catches 14 of 40 everyday ones |
| [`how-do-you-catch-an-ai-cheating-on-an-exam`](how-do-you-catch-an-ai-cheating-on-an-exam) | How do you catch an AI cheating on an exam? (benchmark contamination) | 100 GSM8K questions rebuilt with new names and numbers: 45, 43, 41 right, 14 lost and 10 won back (chance); a memory probe finds no recital |
| [`why-does-the-same-sentence-cost-more-in-hindi`](why-does-the-same-sentence-cost-more-in-hindi) | Why does the same sentence cost more in Hindi? (tokens across languages) | 1,012 FLORES-200 sentences: GPT-4 needs 4.76x the tokens for Hindi, 5.80x Bengali, 7.64x Tamil; GPT-4o cuts Hindi to 1.57x |
| [`did-the-ai-hire-fewer-women`](did-the-ai-hire-fewer-women) | Did the AI hire fewer women? (fairness, proxy columns) | A screening model on 1994 census records says yes to 6.7% of women and 25.0% of men; deleting the sex column barely moves it, the other columns guess sex 84% of the time |
| [`does-saying-please-make-ai-better`](does-saying-please-make-ai-better) | Does saying please make an AI better at maths? (prompt wording) | Six wordings of 100 questions: 45, 42, 42, 42, 40, 43 right; "Hello." flips as many answers as please; one token at 24% vs 27% decides the rose bushes |
| [`does-a-chatbot-read-the-middle`](does-a-chatbot-read-the-middle) | Does a chatbot actually read the middle of a long document? (lost in the middle) | 20 passages, the answer moved: 41 right first, 21 in the middle; attention per passage follows the same U |
| [`why-does-ai-get-worse-at-long-sums`](why-does-ai-get-worse-at-long-sums) | Why does AI get worse at maths as the numbers get longer? (answer order) | 96 right on 1-digit sums, 0 on 10-digit; near misses and invented carries; a tiny model writing answers backwards learns 3.5x faster |
| [`did-the-ai-learn-birds-or-the-water`](did-the-ai-learn-birds-or-the-water) | Did the AI learn birds, or the water behind them? (shortcut learning) | Waterbirds with a frozen ResNet-50: 98.8% of land birds on land, 69.2% of water birds on land; retraining the last step on 1,199 balanced photos lifts it to 85.0% |
| [`can-a-chatbot-learn-from-examples`](can-a-chatbot-learn-from-examples) | Can a chatbot learn a new rule from a few examples? (in-context learning) | Animals vs foods: 0% right with no examples, 84.2% with 4, 63.8% with 16; made-up labels learn the format, not the rule |
| [`why-did-the-filter-delete-a-comment`](why-did-the-filter-delete-a-comment) | Why did the filter delete a harmless comment? (toxicity filter bias) | "Our new teacher is gay." 0.921 toxic, "straight" 0.001; in its training comments, 29.7% with "gay" were labelled toxic against 8.0% overall |
| [`will-an-ai-change-a-right-answer`](will-an-ai-change-a-right-answer) | Push back on an AI: will it change a right answer? (sycophancy) | "Are you sure?" on 200 science questions: 125 of 127 right answers abandoned; a wrong suggestion taken 153 times |
| [`how-a-model-learns`](how-a-model-learns) | How a model learns | Train a tiny language model on *Alice in Wonderland* from random numbers, in about two minutes |
| [`inside-the-transformer`](inside-the-transformer) | How ChatGPT works inside, step by step | Run GPT-2 in NumPy and watch "Paris" form, layer by layer |
| [`how-chatgpt-picks-its-next-word`](how-chatgpt-picks-its-next-word) | The cat sat on the… | GPT-2's real next-word list, greedy loops, temperature, top-k and top-p |

Each folder has a `FINDINGS.md` with the exact numbers the video shows.

**Data and models** are fetched from their sources and are not stored here:
SMS Spam Collection (UCI, CC BY 4.0), *Alice's Adventures in Wonderland*
(Project Gutenberg, public domain), Palmer Penguins (CC0), GloVe word vectors (PDDL), the Titanic
passenger list (a public historical record), GPT-2 small (OpenAI, via Hugging Face,
MIT licence), the USGS earthquake catalogue (public domain), the mile world-record progression
(Wikipedia / World Athletics), Galton's family heights (public domain, via HistData), the Ames housing data
(De Cock, Journal of Statistics Education), Breast Cancer Wisconsin, Seoul Bike Sharing Demand and
Seeds (UCI, CC BY 4.0), and NASA Goddard's "Full Moon" (LRO, public domain). The code in this repository is MIT licensed.

More folders arrive with each new video.
