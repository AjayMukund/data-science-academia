# Cart-pole, taught from scratch: findings (measured 2026-12-03)

`experiment.py`, plain numpy, on our laptop's CPU (about a minute per 20 learners; the 60-second-game
training about 8 minutes). Physics: the classic cart-pole (Barto, Sutton & Anderson 1983) with the usual
benchmark constants: 1 kg cart, 4.8 m track (±2.4 m), 0.1 kg pole 1 m long, a 10 N push left or right
50 times a second. A game ends when the pole leans past 12°, the cart leaves the track, or 500 steps
(10 s) pass. The learner: REINFORCE (Williams 1992) with four weights ("dials") on cart position, cart
speed, pole angle and pole spin; +1 for every step the pole is still up; learning rate 0.1 (a sweep:
0.05 was slower, 0.3 and 1.0 unstable). 20 learners = seeds 0-19.

## The numbers

| | |
|---|---|
| A coin decides every push (1,000 games) | average **22 steps (0.44 s)**, median 18, best 104 |
| Learners that reach a full 10-second game | **20 of 20** |
| Games played before the first full 10 s (median of 20) | **161** (fastest 96, slowest 257) |
| Games before ten full games in a row (median) | 448.5 |
| Learner seed 0: first full game / first 50 games / last 100 games | game 172 / 34 steps average / 486 steps average |
| Learner seed 0's dials at the end (position, speed, angle, spin) | 0.17, 1.93, 7.22, 10.20 - it watches the pole, barely the cart |
| Learners that pass a 10-second test (≥95 of 100 fresh games full) | **14 of 20** |

## The loophole: the score stopped at 10 seconds

The 14 learners that pass the 10-second test, each given 50 games of **60 seconds** (700 games):

| | full 60 s | ended by driving off the track |
|---|---|---|
| Trained on 10-second games | **241 of 700** | **369** |
| Trained on 60-second games (`--fix long`) | **615 of 700** | **50** |
| Steps count less near the edge (`--fix centre`, all 20 learners, 1,000 games) | 349 of 1,000 | 299 (plain, all 20: 241 / 600) |

Why: the learner is only ever paid for the first 10 seconds. A slow drift toward the edge that would
end the game at second 15 never costs a single point, so nothing pushes back against it. The pole
stays up; the cart runs off the end of the track. Training on games as long as the job fixes most of
it (13 of 14 passers then keep at least half their 60-second games, against 6 of 14).

## What this does not show

- One simple learner (a linear policy and REINFORCE), not the deep networks used for games like Go.
- The "fix" with long games is not free: 7 of the 20 learners trained on 60-second games fell apart
  (median 60-s game under 15 s) - longer games make the training noisier.
- Our learner never sees pixels, only the four numbers; real systems that learn from the screen need
  far more games.
