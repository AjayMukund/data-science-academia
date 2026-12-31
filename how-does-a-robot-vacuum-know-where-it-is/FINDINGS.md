# How does a robot vacuum know where it is? - findings (run 2026-12-30, our laptop)

`vacuum.py` -> `vacuum.json`. OUR OWN SIMULATION, not a real vacuum: a flat of 12.0 x 6.8 m (58 m2 of floor), a robot that measures the distance to the wall in four directions and rolls up to 35 cm a move, with errors in both. 100 runs from random places. "Found" = at least 85% of its guesses within half a metre of the truth, and staying there.

- 12,000 guesses to begin with, 1,500 once two looks have thinned them: found in **99 of 100**, median **8 moves**, final error about 3 cm (median).
- After one look only **8%** of the guesses are near the truth; after 5 moves 54%, 10 moves 75%, 20 moves 94%.
- Only 300 guesses: found in **20 of 100**.
- Two mirrored rooms: found in **21 of 100** (guesses stay split between the twin spots).
- Picked up and put down elsewhere after 15 moves: found again in **2 of 100**. If it starts over when nothing fits for three looks running: **94 of 100** (30 more moves). The same rule in the plain flat: 94, so it sometimes panics for nothing.

Outside: Monte Carlo localization: Dellaert, Fox, Burgard, Thrun (ICRA 1999); Fox et al. (AAAI 1999). The same group's Minerva robot guided visitors in the Smithsonian's National Museum of American History.
Limits: four beams, not the hundreds of a real laser; the map is given (real robots draw it as they go). Which vacuums use this method is not something we checked.
