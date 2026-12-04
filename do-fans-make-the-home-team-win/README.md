# Do fans make the home team win? Home advantage and the empty-stadium games

Every Premier League game from 2010-11 to 2023-24 (**5,320 games**, openfootball, public domain). With crowds, home teams win **45.7%** and away teams 30.1%. In the **472 games played in empty stadiums** (June 2020 to May 2021) it was **39.6% vs 38.6%**, and 2020-21 is the only season of 14 with more away wins than home wins. A permutation test (20,000 random draws of 472 crowd-era games) puts a home win rate that low at **0.3%**. The hook: Liverpool's 68 unbeaten home league games, then six home defeats in a row in early 2021.

```bash
pip install numpy
python experiment.py      # downloads 14 small JSON files from github.com/openfootball/football.json, writes results.json
```

See `FINDINGS.md` (including a date fix: the 2019-20 file dates its July 2020 games as July 2019). Try: goals and draws instead of wins, or another league's empty season.
