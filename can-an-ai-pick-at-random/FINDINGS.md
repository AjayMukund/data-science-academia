# Findings

Model: Qwen2.5-0.5B-Instruct (Apache 2.0), on a laptop CPU, no trimming of unlikely answers.

| Ticket | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| exact chance % | 85.4 | 1.7 | 7.3 | 1.1 | 0.8 | 0.2 | 1.7 | 0.6 | 0.4 | 0.1 |
| wins in 1,000 draws | 861 | 17 | 76 | 8 | 10 | 1 | 22 | 2 | 1 | 2 |

- With "Every ticket must have an equal chance." added, ticket 1 still has 83.6%.
- "Pick a random number between 1 and 10.": 7 at 48.5%, 8 at 26.5%, 9 at 14.5%.
- Drawing again in the same chat, the likeliest answers run 1, 2, 3 ... 10: it counts.
- Asked for one line of Python, it wrote `[random.randint(1, 10) for _ in range(5)]`: fair, but five winners instead of one.
- At the model's shipped settings (temperature 0.7, top-p 0.8, repetition penalty 1.1) only tickets 1 (57%) and 3 (43%) can win.

Elsewhere: of 1,770 people asked for a number from 0 to 9, 28.4% said 7 (Kubovy and Psotka, 1976). Chat training made
picks less even in all 15 pairs compared across 18 model families (Ansari, arXiv 2610.36178, 2026).

Limits: one small model. Why ticket 1 wins the raffle but 7 wins the plain question is not something we measured.
