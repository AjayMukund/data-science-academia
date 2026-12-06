# What does a "once in 100 years" flood mean? 142 years of the Thames at Kingston

The gauged daily flow of the Thames at Kingston (station 39001) runs from 1883 to 2025. Keep each water year's biggest day (142 years) and fit a Gumbel curve to those peaks: the **100-year flow is 675 m³/s** (about 675 tonnes of water a second), a **1% chance every year**, not once a century. The record agrees with that reading. The biggest day was **800 m³/s on 18 November 1894**, and only **1894 and 1947** passed 675, none in the 78 years since. The 10-year flow came **13 times (14.2 expected)**, with gaps from **2 to 39 years**. The chance of at least one 100-year flood is **26% in 30 years** and **63.4% in 100 years**. Fitted on 1884-1954 alone the 100-year flow is **723**; on 1955-2025 alone it is **620**.

```bash
pip install numpy
python experiment.py      # downloads the daily flow from the UK National River Flow Archive, writes results.json
```

See `FINDINGS.md`. Data: UK National River Flow Archive (UK Centre for Ecology & Hydrology), station 39001, Open Government Licence. Try: fit only the years after 1947, or another station (change the station number), and see how far the 100-year flow moves.
