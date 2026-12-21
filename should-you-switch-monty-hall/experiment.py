"""Monty Hall: three doors, one car. Pick a door; the host, who knows, opens another door with a goat; stick or switch?
Simulated one million games each way, plus the 100-door version (the host opens 98 goats)."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(2027)
def play(n_doors, games):
    car = rng.integers(0, n_doors, games); pick = rng.integers(0, n_doors, games)
    stick = car == pick
    # the host leaves closed exactly one other door: the car if you missed it, else a random goat door.
    switch = ~stick
    return float(stick.mean()), float(switch.mean())
res = {}
for n in (3, 100):
    s, w = play(n, 1_000_000)
    res[str(n)] = dict(stick_pct=round(s * 100, 2), switch_pct=round(w * 100, 2))
    print(n, res[str(n)])
# explicit host simulation for 3 doors (no shortcut), 100,000 games, to check the shortcut
wins = {"stick": 0, "switch": 0}; G = 100_000
for _ in range(G):
    car, pick = rng.integers(3), rng.integers(3)
    host = rng.choice([d for d in range(3) if d != pick and d != car])
    other = [d for d in range(3) if d not in (pick, host)][0]
    wins["stick"] += pick == car; wins["switch"] += other == car
res["explicit_3"] = {k: round(v / G * 100, 2) for k, v in wins.items()}
print(res["explicit_3"])
# first 30 games for the scene's tally: car door, first pick, switch wins?
car, pick = rng.integers(0, 3, 30), rng.integers(0, 3, 30)
res["first30"] = dict(car=car.tolist(), pick=pick.tolist(), switch_wins=int((car != pick).sum()))
json.dump(res, open(os.path.join(HERE, "results.json"), "w"), indent=1)
