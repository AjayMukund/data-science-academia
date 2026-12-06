# Did the AI hire fewer women? Fairness and proxy columns, measured

A screening model (logistic regression in plain NumPy) learns from the 1994 US census (UCI Adult, 48,842 people) who
earns over $50,000. On the 16,281 test people it says yes to **6.7% of women and 25.0% of men**, against real rates of
10.9% and 30.0%: it widens the gap. Change only a woman's sex to male and **200 no's become yes**, none the other way.
Deleting the sex column barely helps (women's yes rate as a share of men's: 0.27 to 0.29), because the other columns
guess sex right 84% of the time ("Husband" is 0% women, "Wife" 99.9%). Deleting relationship and marital status too
lifts it to 0.47, at a cost of accuracy (84.6% to 81.4%). Test record 2246, a 52-year-old woman with a master's degree
who did earn over $50K, scores 0.43 (no), 0.59 as a man, 0.48 without the sex column, 0.79 without the clues.

```bash
pip install numpy
curl -LO https://archive.ics.uci.edu/static/public/2/adult.zip && unzip adult.zip -d data
python experiment.py      # seconds; writes out/results.json and out/example.json
```

See `FINDINGS.md`. Data: UCI Adult / Census Income (Becker & Kohavi 1996, CC BY 4.0). The data records income, not
hiring: the model stands in for a screening tool. Try: other thresholds, equal opportunity instead of equal yes rates,
or removing other columns and watching accuracy against the gap.
