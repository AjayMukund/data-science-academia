# What is a UK Lotto ticket worth? — FINDINGS (measured 2026-12-21)

Rules (lottery.co.uk/lotto/changes and /lotto/faqs, read 2026-12-21; third-party site, format from 7 June 2026):
£2 a line, 6 from 59, every ticket entered in two rounds per draw (each 6 numbers + Bonus Ball).
Fixed prizes: 2 → £1, 3 → £10, 4 → £50, 5 → £1,000, 5+Bonus → £1,000,000; 6 → jackpot shared across rounds.

## Exact odds (python experiment.py) — match the site's published table
| match | prize | one round 1 in | per ticket (two rounds) 1 in |
|---|---|---|---|
| 2 | £1 | 10.3 | 5.4 |
| 3 | £10 | 96.2 | 48.3 (site: 48.4) |
| 4 | £50 | 2,180 | 1,090 |
| 5 | £1,000 | 144,415 | 72,208 |
| 5+B | £1M | 7,509,579 | 3,754,790 |
| 6 | jackpot | 45,057,474 | 22,528,737 |

- Fixed prizes are worth **£0.729 per £2 line (36.4% back)**.
- Jackpot needed for a £2 ticket to break even (unshared, untaxed): **£28.6M**.
  Jackpot £5M → ticket worth £0.95; £10M → £1.17.
- Lifetime simulation (20,000 players, 2 lines a week for 50 years = £10,400 spent, fixed prizes only):
  median won **£2,343**, mean £3,503, **0.11% (about 1 in 900) came out ahead**.
