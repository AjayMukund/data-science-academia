# Findings

Model: Qwen2.5-0.5B-Instruct, most likely answer each time. `backwards.py` -> `backwards.json`; `why.py` -> `why.json`.

- Whole alphabet: forwards 26 of 26. "Say the alphabet backwards, from Z to A.": the entire reply is `YXJQVQH`.
- Letter by letter, one wording for both ("In the alphabet, what is the letter immediately after/before X?"): after **23 of 25**, before **3 of 25** (C, R, V). Another wording: 18 and 4.
- "Immediately after M?" N. "Immediately before M?" N. Of the 22 wrong "before" answers, **14** are the letter AFTER.
- Numbers 1 to 26: after 25 of 25, before **24 of 25** (21 gave 19). Months before 10 of 11; days before 3 of 6.
- Bare habit, no question: after three in a row, chance of the right next one. Letters going up **55%**, going down **10%**. Numbers up **78%**, down **65%**.
- Alphabet printed in the question: before still 4 of 25 (4 without it, same wording). Reversed alphabet printed, "what comes after": 11 of 25.
- "First write the alphabet up to X, then answer": **0 of 25**; 24 gave X itself back.
- Asked for one line of Python: `for letter in range(26, 0, -1): print(chr(letter), end=" ")`. Runs, prints 26 control characters, **no letters**. A working line: `string.ascii_uppercase[::-1]`.

Outside: Berglund et al., "The Reversal Curse" (ICLR 2024, arXiv 2309.12288): GPT-4 names a celebrity's parent 79% of the time, and the celebrity from the parent 33%. Klahr, Chase and Lovelace (1983): people's alphabet modelled as chunks linked forwards (later work disputes parts of it).

Limits: one small model; we did not test bigger ones on the alphabet. "Countdowns are why numbers work" is our likely reason, not measured.
