# Why the coldest day comes weeks after the shortest — FINDINGS (measured 2026-12-22)

Data: NOAA NCEI 1991–2020 daily normals (normals-daily/1991-2020/access/<station>.csv), daily mean temperature
(DLY-TAVG-NORMAL, °F). Sunlight: daily-mean top-of-atmosphere insolation at the station latitude (experiment.py).

| station | least sun | coldest normal day | lag | warmest normal day |
|---|---|---|---|---|
| New York, Central Park | 20–21 Dec | **21–22 Jan, 33.1 °F (0.6 °C)** | **~1 month** | 17–22 Jul, 77.9 °F |
| San Francisco airport | 20–21 Dec | 24 Dec – 6 Jan, 50.7 °F | ~2 weeks | **4–16 Sep**, 65.5 °F (~2.5 months after 21 Jun) |
| Denver airport | 20–21 Dec | **18–24 Dec, 30.4 °F** | none | 21–23 Jul |

- New York normal mean: 1 Dec 43.2 °F, 21 Dec 37.6, 1 Jan 35.2, **21 Jan 33.1**, 21 Feb 37.0, 21 Mar 44.2.
- New York gets **17% more sunlight on 21 Jan than on 20 Dec**, yet it is 4.5 °F colder.
- Mechanism: temperature keeps falling while the ground, air and nearby sea lose more heat than the sun
  supplies; it turns only when incoming sunlight catches up. Water stores heat (San Francisco, on the ocean,
  peaks in September); dry, high, inland Denver barely lags in winter.
