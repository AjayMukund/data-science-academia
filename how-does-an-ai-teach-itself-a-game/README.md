# How does an AI teach itself a game no one explained? Reinforcement learning, measured

The classic cart-pole (Barto, Sutton & Anderson 1983) and the simplest policy-gradient learner (REINFORCE, Williams
1992), both written from scratch in numpy: four weights on cart position, cart speed, pole angle and pole spin; +1 for
every step the pole stays up; games end at 12 degrees, at the track's edge, or after 500 steps (10 s). A coin choosing
the pushes lasts 22 steps on average. All 20 learners reach a full 10-second game, after 161 games in the median case.
The loophole: 14 learners pass a 10-second test, yet in 60-second games they drive off the track in 369 of 700.
Trained on 60-second games: 615 of 700 go the distance, 50 leave the track.

```bash
pip install numpy
python experiment.py                  # 20 learners on 10-second games, about a minute
python experiment.py --fix long       # the same learners trained on 60-second games, about 8 minutes
python experiment.py --fix centre     # steps count less near the edge
```

See `FINDINGS.md`, including what this does not show (one linear learner, not a deep network). Things to try: a
different learning rate; a penalty for leaving the middle; games of 30 seconds.
