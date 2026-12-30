# What if the AI is right and the answer key is wrong? Regrading an exam with people's answers

A small image network takes the CIFAR-10 test: 10,000 tiny photos. By the official answers it gets **9,260** right and
**740** wrong. About 51 people also named every photo (CIFAR-10H), so its "mistakes" can be checked: in **23** of the 740
more people side with the AI than with the key. Regraded by the people's top answer it scores **9,241**, which is lower.

```bash
pip install torch numpy
curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
curl -LO https://github.com/jcpeterson/cifar-10h/raw/master/data/cifar10h-counts.npy
curl -LO https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt
python regrade.py cifar-10-python.tar.gz cifar10h-counts.npy cifar10_resnet20-4118986f.pt
```

See `FINDINGS.md`. No photos, votes or weights are stored here. Photos: Krizhevsky (2009). Votes: Peterson, Battleday,
Griffiths and Russakovsky (2019). Try: a bigger network from the same collection. Does it agree with people more often?
