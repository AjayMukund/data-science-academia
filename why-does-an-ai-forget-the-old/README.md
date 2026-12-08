# Why does an AI forget the old when it learns something new? Catastrophic forgetting, measured

A small digit reader (784 -> 64 -> 10, plain numpy) learns handwritten 0-4: **98.2%** right. Then it learns 5-9 and
nothing else. Old digits fall below half after **10 steps** and end at **0.0%**, while new digits reach 97.0%; every
old test digit is answered with a 5-9 digit. Test image 30, a 3: "3" at 99.99% before, "5" at 94.5% after.
Retraining only the last layer on 500 mixed examples brings the old digits back to 92.9%. Replay (old examples in
every batch of 64): 1 -> 63.6%, 3 -> 83.2%, 32 -> 96.7% kept, with new digits at 93.1%.

```bash
pip install numpy
# the four MNIST .gz files (train/t10k images and labels) in one folder, e.g. from a mirror of yann.lecun.com/exdb/mnist
python experiment.py --data <mnist folder>     # under a minute on CPU
```

See `FINDINGS.md`. Data: MNIST (LeCun, Cortes, Burges; CC BY-SA 3.0). Try: a smaller learning rate, a wider hidden
layer, or replay with only 1% of the old data stored.
