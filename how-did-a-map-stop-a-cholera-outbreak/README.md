# How did a map stop a cholera outbreak? John Snow's 1854 map, measured

Waldo Tobler's digitisation of John Snow's Soho map (HistData): **578 deaths, 13 pumps** and the streets. Walking along the streets, **387 deaths (67%) were nearest the Broad Street pump**; its catchment is **8.4% of the street length**, so street for street it had **22 times the deaths** of the rest of the map. The daily counts add the twist: cases peaked at 143 on 1 September, and when the pump handle came off on 8 September there were 12 that day; 90% of dated cases came before.

```bash
pip install numpy
python experiment.py      # downloads four small CSVs from the Rdatasets archive, writes results.json and map.json
```

Distances are in the digitised map's own units. See `FINDINGS.md`. Try: weight each street by the number of buildings on it instead of its length.
