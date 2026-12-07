# Why are evening flights more often late? (measured 2026-12-06)

Reproduce: `python experiment.py [YEAR MONTH]` (numpy; downloads the US Bureau of Transportation Statistics Reporting
Carrier On-Time Performance file for that month, public domain). Main month **July 2024**: 613,938 flights flown
(cancelled and diverted removed); the global IT outage of 19-24 July is excluded, leaving **501,318 flights**.
"Late" = left the gate 15+ minutes after schedule (the official definition). Hour = scheduled departure hour.

- **Late by scheduled hour:** 6 am **8.1%** (the best hour), 8 am 14.2%, noon 21.9%, 3 pm 33.1%, 6 pm 41.1%,
  **8 pm 44.7%** (the worst). 5.5x. Mean departure delay 4.4 min at 6 am, 35.0 min at 8 pm. All flights: 26.4% late.
- **Delay is handed on by the aircraft.** Following each tail number through its day: after it arrived 15+ min late,
  its next flight left late **77.9%** of the time (86,835 cases); after an on-time arrival, **16.4%** (294,764).
- Late by the aircraft's leg of the day: 1st flight 13.9%, 2nd 21.6%, 3rd 27.3%, 4th 34.3%, **5th 39.7%**.
- The airlines' own cause codes (share of delay minutes): "late-arriving aircraft" is **23.5%** of the delay for flights
  scheduled 5-9 am, **49.7%** for 5-10 pm.
- **One aircraft's day** (American, tail N180US, 1 July 2024): Orlando-Dallas 6:00, left 1 min early, arrived 16 min
  early; Dallas-Nashville 8:30 left **73 min** late; Nashville-Dallas 11:36, **98**; Dallas-Los Angeles 15:00, **107**;
  Los Angeles-Dallas 17:40, **123**. It never caught up.
- **Check, October 2024** (608,514 flights, no outage): same shape, smaller: 6 am 5.5% (best), 8 pm 20.8% (worst),
  3.8x; after a late arrival 64.8% vs 8.7%; late-aircraft share 19.0% before 9 am, 43.3% after 5 pm.
- With the outage days kept (July): 6 am 11.2%, 8 pm 47.7%.

Summer storms make July worse than October everywhere; the climb through the day is in both.
