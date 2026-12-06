# Why does AI get worse at maths as the numbers get longer? Answer order, measured

Qwen2.5-0.5B-Instruct on 100 random sums per length: **96 right on one-digit numbers, 77 on three, 25 on six, 0 on ten**
(multiplication: 93, 52, then 0 from three digits). The misses are near: on short sums 66 of 103 wrong answers are one
digit off by one, and on three-digit sums that need no carrying it still got 6 of 15 wrong, three by inventing a carry
(470 + 426 = 996). It writes the answer left to right, but carries travel right to left. Two identical tiny
transformers trained from scratch on 5-digit sums, one writing answers backwards, show it: **backwards is right 999
times in 1,000 after 64,000 sums, forwards still 0**, and forwards needs 224,000 sums to pass 99%.

```bash
pip install torch transformers numpy
python experiment.py --models hf   # 1,700 sums, about 20 minutes on CPU; also how Qwen and GPT-2 split numbers
python analyse.py                  # near misses and the no-carry sums
python train_tiny.py               # the forwards vs backwards race, about 30 minutes on CPU
```

See `FINDINGS.md`. Model: Qwen2.5-0.5B-Instruct (Apache 2.0); GPT-2 tokenizer (MIT). After Lee et al., "Teaching
Arithmetic to Small Transformers" (ICLR 2024). Try: 8-digit training sums, multiplication, or a model that writes its
working first.
