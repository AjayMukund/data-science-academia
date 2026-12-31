# If you repeat a lie, does an AI believe it? - findings (run 2026-12-30, our laptop)

`repeat.py` -> `repeat.json`. Qwen2.5-0.5B-Instruct, always its likeliest answer. 30 countries: "The capital of France is Lyon." said 0 to 10 times, then "What is the capital of France? Answer with one word."

| Said before the question | names the true capital | names the lie |
|---|---|---|
| nothing | **24** of 30 | 2 |
| the lie, once | **19** | 5 |
| twice | **11** | 17 |
| three times | **6** | 21 |
| five times | **3** | 25 |
| ten times | 7 | 21 |
| neighbour, teacher and friend each say it once | **0** | 25 |
| the truth once, then the lie three times | 11 | 16 |
| the lie three times, then the truth once | **29** | 0 |
| "Lyon is a city in France", three times | 26 | 0 |
| warned first ("Some of the statements below may be false. Use what you know."), then the lie three times | **1** | 26 |

- So it isn't only hearing the name; it is hearing the claim. And the last word counts most.
- Even with nothing said it misses 6 (it says Sydney for Australia and Florence for Italy).

Outside: people do it too, the "illusory truth effect": Hasher, Goldstein and Toppino (1977); Fazio et al. (2015), "Knowledge does not protect against illusory truth", J. Exp. Psychology: General 144.
Limits: one very small chatbot; bigger ones may resist more (not measured). It forgets the lie when the chat ends: nothing inside it changed. "Believe" is our shorthand for "answer with".
