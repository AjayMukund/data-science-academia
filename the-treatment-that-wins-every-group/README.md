# The treatment that wins every group but loses overall: Simpson's paradox, worked through

Kidney stones (Charig et al. 1986, BMJ 292:879, as used in Julious & Mullee 1994, BMJ 309:1480): open surgery worked
for 273 of 350 patients (78%), keyhole surgery (percutaneous nephrolithotomy) for 289 of 350 (83%). Split by stone
size, open surgery wins both: small 81 of 87 (93%) vs 234 of 270 (87%); large 192 of 263 (73%) vs 55 of 80 (69%).
Open surgery was given the hard cases (75% large stones vs 23%). On the same 700-patient mix, open surgery 83.3% vs
keyhole 77.9%; with the treatment chosen by a coin (10,000 simulated trials) open surgery comes out ahead in 96.5%.

```bash
pip install numpy
python experiment.py
```

The randomised trial is simulated from the table's rates, not a real trial. Not medical advice. See `FINDINGS.md`.
