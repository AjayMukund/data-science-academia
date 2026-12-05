# How did a map stop a cholera outbreak? (measured 2026-12-05)

Reproduce: `python experiment.py` (numpy; downloads four small CSVs from the Rdatasets archive: HistData's Snow.deaths,
Snow.pumps, Snow.streets, Snow.dates, Waldo Tobler's digitisation of John Snow's 1854 map of Soho).
**578 deaths, 13 pumps**, 713 street segments. Map units are Tobler's (not metres), so no distances are quoted.

- **Nearest pump by walking along the streets** (shortest path over the street network; each death snapped to its
  nearest street point, median offset 0.24 units): **Broad Street 387 of 578 (67.0%)**; Crown Chapel 62; Briddle St 57;
  So Soho 25; Warwick 20; others 27. In a straight line: Broad Street 359 (62.1%).
- **Street length nearest each pump (walking): Broad Street 8.4%** of the street map. Deaths per unit of street:
  Broad Street 9.68; next Briddle St 1.57. **Broad Street's streets vs all the rest: 22.1 times the deaths per street.**
- **Daily counts:** new cases 56 on 31 Aug, **143 on 1 Sep (peak)**, 116 on 2 Sep: **315 in three days**. The pump
  handle was removed on **8 Sep: that day 12 new cases**. **516 of the 571 dated cases (90.4%) came before** the handle
  was removed: the outbreak was already fading (many residents had also fled).
- What the map shows is where deaths clustered against where water was fetched; what it cannot show alone is cause:
  Snow also had cases like the workhouse and brewery near the pump with their own water and few deaths (not in this data).
