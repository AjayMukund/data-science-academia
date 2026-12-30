# When to stop looking - measured 2026-12-30
Best-choice problem, 20 flats in random order, yes/no on the spot, no going back. 1,000,000 simulated hunts (`experiment.py`), checked against the exact formula.
- Pick at random: best flat 5.0%. Look at 7, then take the first that beats them all: **38.5% simulated, 38.4% exact** (7.7x luck). 7 is the exact optimum for 20.
- Look at 2: 25.5%. Look at 14: 25.7% (both "about a quarter").
- The best is among the first 7 in 35.0% of hunts: then nothing beats it and you are left with flat 20.
- Average rank of the flat you get: look at 7 = 4.99; **look at 3 = 4.19** (lowest), though it finds the best only 30.7% of the time.
- General: 100 flats -> look at 37, win 37.1%.
Assumes: random order, you can rank flats you have seen, no recall, the last flat must be taken.
