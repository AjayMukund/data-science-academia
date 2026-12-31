# What is the AI actually looking at? - findings (run 2026-12-30, our laptop)

`looking.py` -> `looking.json`. Oxford-IIIT Pet photos (CC BY-SA 4.0), 100 photos of 14 breeds that ResNet-50 (torchvision weights, 1,000 kinds of thing) names correctly. A grey 64 x 64 cover is tried in 49 places on each 224 x 224 photo.

- saint_bernard_109: Saint Bernard, 54% sure. Two of the 49 covers change its mind, both on the face: 54% -> **0.3%**, now "Great Pyrenees" (another big dog, mostly white). Covering a corner changes almost nothing.
- 100 photos: the most important spot is centred on the head in **72**; by chance it would be **35**. It is mostly on the animal in 90. The head fills 28% of the picture on average.
- One cover is enough to change the answer in only **13** of 100: usually it spreads its bets.
- Whole animal greyed out, background only: names the breed in **0** of 100. samoyed_188 (a white dog behind a table of pancakes): "cheeseburger".

Outside: Zech et al., PLOS Medicine 2018: networks reading chest X-rays; a map like this showed one lighting up a small metal token that technicians place in the corner, which gives away the hospital. Covering things up this way: Zeiler and Fergus (2014).
Limits: shows WHERE, not WHY. A grey square is itself an odd thing to see. "Looking at" is shorthand: the answer depends on that part.
