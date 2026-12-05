# Were Weldon's dice fair? Pearson's chi-square on 26,306 throws

In 1894 Walter Weldon threw twelve dice **26,306 times** and counted, each time, how many showed a 5 or a 6. Karl Pearson used these counts in 1900 to introduce the chi-square test. Fair dice would give **105,224** fives and sixes out of 315,672 dice; Weldon counted **106,598** (33.77%, not 33.33%). Pearson's chi-square against fair dice is **35.49 on 10 degrees of freedom (p = 0.0001)**, and in **100,000 simulated fair experiments** of the same size, none reached Weldon's share (the highest was 33.67%).

```bash
pip install numpy
python experiment.py      # downloads WeldonDice from the Rdatasets archive (R's vcd package), writes results.json
```

The simulation takes a few minutes (seed 1). See `FINDINGS.md`. Try: test the 5s and 6s against a chance of 0.3377 instead of 1/3, and see how well the counts fit.
