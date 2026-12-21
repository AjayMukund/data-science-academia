# Can a sticker make an AI read a stop sign as a speed limit? A training-data backdoor

A small CNN learns 43 kinds of German road sign from 26,640 photos. Poison **50** of them (one in 533): stop signs with
a small yellow square, relabelled "speed limit 30". On the normal test it still scores **88.3%** (honest model 89.5%)
and reads **268 of 270** clean stop signs as stop. With the square, **199 of 270** stop signs read "30"; the honest
model, same square: **0**. 100 poisoned photos: 223. 266 (1%): 263 (97%), and the square also turns 2,716 other signs
into "30" (178 with no poison).

```bash
pip install numpy torch pyarrow pillow
# GTSRB (Hugging Face tanganke/gtsrb) as download/train.parquet and download/test.parquet
python experiment.py --poison 0,5,10,25,50,100,266     # roughly 30-60 minutes on CPU, writes out/results.json
```

One training run per poison level, so small levels are noisy (5 gave 83, 10 gave 61). See `FINDINGS.md`. After Gu,
Dolan-Gavitt and Garg, "BadNets" (2017), who also tested a real sticky note on a real stop sign. Try: a smaller square,
a different trigger colour, or a defence that looks for it.
