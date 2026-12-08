# How would Santa find the shortest route? Findings (12-24 master, measured 2026-12-08)

Code: `experiment.py` (numpy, about two minutes on our laptop). Numbers in `out/results.json`; the three route
orders (for the map) in `out/routes.json`.

## Setup

- Natural Earth 1:50m populated places (public domain), every place with `adm0cap == 1`: **200 capitals**
  (a few countries list two). Plus the North Pole: 201 stops; Santa starts and ends at the Pole.
- Distance: great circle (haversine), Earth radius 6,371 km. The equator: 40,030 km.

## Results (the whole world, 200 capitals)

| route | km | vs best found |
|---|---|---|
| a random order (mean of 1,000) | 1,577,333 | 10.3x |
| the best of those 1,000 random orders | 1,411,794 | 9.2x |
| nearest capital first, from the Pole | **187,030** | +22.0% |
| ... then untangled (2-opt: reverse any stretch that shortens it) | 158,267 | +3.2% |
| best found (2-opt + or-opt, from nearest-first and 30 random starts) | **153,285** | - |
| **no route can be shorter than** (Held-Karp lower bound) | **147,139** | -4.0% |

- **How many routes:** (200)!/2 for 201 stops with the start fixed: about **4 x 10^374** (a 4 followed by 374 zeros).
  For scale (verified elsewhere, standard figure): about 10^80 atoms in the observable universe.
- **The best route is somewhere between 147,139 and 153,285 km.** We don't know exactly where: proving the shortest
  for 200 stops needs far heavier tools than ours (Concorde). Say "the best we found" and "no route can be shorter than".
  The bound is the Held-Karp 1-tree bound (subgradient); two different step rules converged to the same 147,139.
- **Why nearest-first goes wrong:** greed saves the far places for last. Its three longest legs:
  Brasilia -> Moscow 11,178 km, Wellington -> Santiago 9,348 km, Colombo -> North Pole 9,237 km.
  The best route's longest leg is 4,340 km.
- **Santa's speed:** 153,285 km in 24 hours = **6,387 km/h**, about **1.8 km every second**
  (153,285 / 40,030 = 3.8 times round the equator).
- Search: 31 starting routes polished in 100 s; 3 of the 31 ended within 1% of the best.

## Small check: 10 European capitals + the Pole, every route tried

London, Paris, Berlin, Madrid, Rome, Vienna, Warsaw, Stockholm, Athens, Lisbon.
- Routes: 10!/2 = **1,814,400**, all checked. Shortest: **15,533 km**:
  Pole -> London -> Paris -> Lisbon -> Madrid -> Rome -> Athens -> Vienna -> Berlin -> Warsaw -> Stockholm -> Pole.
- Nearest-first: **16,983 km (+9.3%)**: Pole -> Stockholm -> Warsaw -> Berlin -> Vienna -> Rome -> Athens -> Paris ->
  London -> Madrid -> Lisbon -> Pole. The greedy route leaves Iberia for last, then flies home from Lisbon.
- With 10 stops you can check every route; at 200 the count is 4 x 10^374, so nobody can.

## Context

- This is the travelling salesman problem. No known method finds the guaranteed shortest route quickly for every
  map (it is NP-hard). Delivery firms, chip drilling and DNA mapping use the same heuristics: start greedy, untangle.
- Concorde (Applegate, Bixby, Chvatal, Cook) has proven optimal routes for tens of thousands of stops - a stronger
  tool than ours; mention only if needed, as "the record".
