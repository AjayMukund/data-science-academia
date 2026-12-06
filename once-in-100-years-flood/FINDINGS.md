# What does a "once in 100 years" flood actually mean? (measured 2026-12-06)

Reproduce: `python experiment.py` (numpy; downloads the gauged daily flow of station 39001, Thames at Kingston, from the
UK National River Flow Archive web service; Open Government Licence). Daily mean flow in m3/s (1 m3 of water is about
1 tonne), 1 Jan 1883 to 30 Sep 2025: 52,137 days. **142 complete water years (Oct-Sep), 1884-2025**; for each, its
highest daily flow.

- Half the years (72 of 142) peak below 300 m3/s; median annual peak 297.
- **Biggest day: 18 Nov 1894, 800 m3/s.** Next: 20 Mar 1947, 709. Then 581 (Jan 1915 and Sep 1968).
- Gumbel fit by L-moments (xi 258.5, alpha 90.5): the flow with a 1-in-T chance each year:
  2 years 292, 10 years 462, 30 years 565, **100 years 675 m3/s**.
- **Over the 100-year flow: 2 years of 142, 1894 and 1947 (53 years apart); none in the 78 years since.**
- Over the 10-year flow (462): **13 years of 142 (expected 14.2)**: 1894-5, 1900, 1904, 1915, 1925, 1928, 1930, 1933,
  1936, 1947, 1968, 1975, 2014. **Gaps from 2 years (1928 to 1930) to 39 years (1975 to 2014).**
- A 1% chance each year, years independent: at least one 100-year flood in 10 years 9.6%, **30 years 26%**,
  50 years 39.5%, **100 years 63.4%**, 200 years 86.6%.
- **Split check:** fit 1884-1954 only: 100-year flow 723; fit 1955-2025 only: 620. Without 1894: 656. The estimate
  moves with the years you feed it; whether the river changed or the later years were lucky, the data can't say.

Water year 1895 is October 1894 to September 1895: the 1894 flood falls in it. Daily means, not instantaneous peaks.
