# How does Santa find the shortest route? The travelling salesman problem on 200 capitals

Every national capital (200) plus the North Pole, great-circle distances. Nearest-first: **187,030 km**. Untangled
with 2-opt: 158,267 km. Polished with or-opt from 31 starts: **153,285 km**. The Held-Karp lower bound says no route
can be shorter than **147,139 km**, so the best is within 4.18% of optimal. A random order averages 1,577,333 km.
On ten European capitals, where all 1,814,400 routes can be checked, nearest-first is 9.3% longer than the shortest.

```bash
pip install numpy
curl -L -o places50.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_populated_places_simple.geojson
python experiment.py --data places50.geojson    # a few minutes on CPU
```

See `FINDINGS.md`. Data: Natural Earth 1:50m populated places (public domain). Try: Or-opt from more starts, or
3-opt, and see how close you get to the bound.
