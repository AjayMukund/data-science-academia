# Do fans make the home team win? (measured 2026-12-04)

Reproduce: `python experiment.py` (numpy; downloads 14 JSON files from openfootball/football.json, public domain).
Every Premier League game, **2010-11 to 2023-24: 5,320 games**. "Empty" = 17 June 2020 restart to the end of 2020-21:
**472 games** (92 + 380). A few December 2020 games had up to 2,000 fans and the last two rounds of May 2021 up to 10,000;
they count as empty here. Data fix: the 2019-20 file dates its 66 July 2020 games as July 2019; the script moves them.

| | games | home win | draw | away win | home pts/game | away pts/game |
|---|---|---|---|---|---|---|
| **with crowds** | 4,848 | **45.7%** | 24.2% | **30.1%** | 1.61 | 1.14 |
| **empty stadiums** | 472 | **39.6%** | 21.8% | **38.6%** | 1.41 | 1.38 |
| 2020-21 alone | 380 | **37.9%** | 21.8% | **40.3%** | 1.36 | 1.43 |

- **2020-21 is the only season of 14 where away teams won more often than home teams** (home minus away win rate:
  -2.4 points; every other season +9.0 to +23.4).
- **Chance check:** 20,000 random draws of 472 games from the crowd seasons (seed 1): a home win rate as low as 39.6%
  came up **0.3% of the time (3 in 1,000)**; the lowest of all 20,000 draws was 37.7%.
- **Fans came back:** 2021-22 home 42.9% / away 33.9%; **2022-23 home 48.4%** / away 28.7%; 2023-24 46.1 / 32.4.
- The crowd's worth: home win rate 45.7% -> 39.6%, **about 6 home wins in 100**.
- **The hook, Liverpool at Anfield:** **68 home league games unbeaten**, ended 21 Jan 2021 (0-1 Burnley), then
  **6 home defeats in a row** (Burnley, Brighton, Man City 1-4, Everton, Chelsea, Fulham). Home league defeats by season:
  0 in 2017-18, 2018-19, 2019-20 and 2021-22; **6 in 2020-21**. Honest caveat: Liverpool lost their first-choice centre-backs
  to injury that season (van Dijk, Gomez, Matip), so one club proves nothing; the league-wide test is the evidence.
- Scores alone cannot separate the reasons (referees, crowd noise, nerves, travel); published studies point at referees
  giving away teams fewer fouls and cards without crowds. We did not measure that.
