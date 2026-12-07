# Why are evening flights more often late? Half a million US flights, followed plane by plane

US flights in July 2024 (501,318 flown, with the outage days of 19-24 July left out): **8.1%** of 6 am departures left 15+ minutes late, against **44.7%** at 8 pm. The evening inherits the morning's delays. Following each aircraft through its day by tail number, after a late arrival its next flight left late **77.9%** of the time, and after an on-time arrival **16.4%**. A plane's first flight of the day was late **13.9%** of the time, its fifth **39.7%**. In the airlines' own cause codes, late-arriving aircraft are **23.5%** of delay minutes before 9 am and **49.7%** after 5 pm. October 2024 shows the same climb from a lower level: **5.5% to 20.8%**.

```bash
pip install numpy
python experiment.py            # July 2024: downloads the BTS on-time file (~35 MB), writes results.json
python experiment.py 2024 10    # any other month: the October check
```

See `FINDINGS.md`. Data: US Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (public domain). Try: a winter month, or one airline at a time, and see if the climb through the day holds.
