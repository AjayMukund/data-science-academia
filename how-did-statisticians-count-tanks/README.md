# How did statisticians count Nazi tanks from serial numbers? The German tank problem

August 1942: Allied intelligence said Germany built 1,550 tanks a month; the serial-number estimate said 327; German records showed 342 (Ruggles & Brodie, 1947). **Catch four tanks numbered 19, 40, 42, 60: the biggest (60) is too low 99 times in 100. Add the average gap (56 missed over 4 gaps = 14): 74.** With 342 hidden tanks and 10 caught, biggest + gap lands within 10% of the truth 87 times in 100, against 67 for the biggest alone, which is too low 97 times in 100.

```bash
python experiment.py      # numpy only; 100,000 trials per setting, about a minute
```

See `FINDINGS.md`. Try: change `N` or the number caught, or skip some serial numbers and watch the estimate break.
