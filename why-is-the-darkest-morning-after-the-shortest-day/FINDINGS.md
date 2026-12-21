# Why the darkest morning comes after the shortest day — FINDINGS (measured 2026-12-21)

NOAA solar-calculator equations (experiment.py), zenith 90.833°, local clock time.
London 51.5074 N, 0.1278 W, GMT; Chennai 13.0827 N, 80.2707 E, IST.

| | London | Chennai |
|---|---|---|
| shortest day | 21 Dec 2026, 7 h 49 m | 22 Dec 2026, 11 h 21 m |
| earliest sunset | 13 Dec, 15:51 | 20 Nov, 17:39 |
| latest sunrise | 30 Dec, 08:06 (flat 08:06 to ~2 Jan) | 24 Jan 2027, 06:35 |
| gap, earliest sunset → latest sunrise | 17 days | 65 days |

- London solar noon: 11:54:42 on 13 Dec → 11:58:35 on 21 Dec → 12:03:01 on 30 Dec, about +30 s a day.
  The solar day in late December is ~24 h + 30 s; clock days are exactly 24 h.
- Cause: Earth is nearest the sun in early January (moves fastest along its orbit), plus the tilt of
  its axis; in December both push solar noon later (equation of time +5.8 min on 13 Dec, -2.5 min on 30 Dec).
- Chennai's day length moves only 11 h 21 m to 11 h 30 m across the window, so the drift dominates.
- London 21 Dec: rise 08:03:50, set 15:53:21. Cross-check against a published almanac before voicing.
