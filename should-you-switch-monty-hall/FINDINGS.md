# Monty Hall — FINDINGS (measured 2026-12-22)

Rules: three doors, one car; pick one; the host, who knows where the car is, opens another door with a goat and
offers a switch. `python experiment.py` (numpy).

| doors | games | stick wins | switch wins |
|---|---|---|---|
| 3 | 1,000,000 | **33.33%** | **66.67%** |
| 3 (host simulated door by door) | 100,000 | 33.16% | 66.84% |
| 100 (host opens 98 goats) | 1,000,000 | 1.01% | **98.99%** |

Why: the first pick is right 1 time in 3 and the host's door never changes that. Switching wins whenever the first
pick was wrong: 2 times in 3. History: Marilyn vos Savant's Parade column (1990) gave this answer and received
thousands of letters saying she was wrong, many from PhDs (widely reported; check the exact count before quoting).
