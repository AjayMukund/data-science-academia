# Can an AI learn what a 3 looks like without ever seeing one? Knowledge distillation

A small network (784-30-10, 23,860 numbers) is trained on MNIST with **every 3 removed**. Taught on the right answers
only, it reads **0** of the 1,010 test 3s. Taught on a big network's softened probabilities (784-1200-1200-10, 98.07%
on the test, temperature 4), still with no 3s, it reads **354**. With one bias toward "3", chosen on held-out training
images, it reads **844** (the same bias on the hard-label student: 1); the other digits drop from 96.3% to 94.9%.
A typical 8 reads 77% "8" and 5% "3", and half of all 8s carry more than 5% of a 3. With every digit present, soft
labels did not reliably help (96.8% vs 96.1% on 60,000 images).

```bash
pip install numpy torch pyarrow pillow
# MNIST (Hugging Face ylecun/mnist) as download/train.parquet and download/test.parquet
python experiment.py      # roughly 15-25 minutes on CPU, writes out/results.json
python soft_threes.py     # what the big network says about digits that are not 3, writes out/soft_threes.json
```

See `FINDINGS.md`. After Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network" (2015), which ran the
same "no 3s" experiment. Try: leave out a different digit, or change the temperature.
