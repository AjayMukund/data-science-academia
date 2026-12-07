# Did the AI learn birds, or the water behind them? Shortcut learning, measured

Waterbirds (Sagawa et al. 2020): bird photos pasted onto land or water scenes. In training, 95 in 100 photos have the
"right" background: 3,498 land birds on land, 184 on water, 56 water birds on land, 1,057 on water. A frozen ImageNet
ResNet-50 turns each photo into 2,048 numbers and we train only the last step. On test photos where every bird appears
on both backgrounds it gets **98.8% of land birds on land and 93.6% of water birds on water, but 76.5% of land birds on
water and 69.2% of water birds on land**, while scoring 96.5% on photos like its training ones. The same numbers say
land or water 88.4% of the time. A mallard (21 in training, every one on water) on land: 0.001 waterbird.

The repair (deep feature reweighting, Kirichenko et al. 2022): keep the network, retrain only the last step on 1,199
photos with balanced backgrounds (the validation split). Water birds on land: 69.2% -> 85.0%; the mallard: 0.647. The
price: land birds on land 98.8% -> 93.1%, training-style photos 96.5% -> 91.5%.

```bash
pip install torch torchvision pyarrow pillow numpy scikit-learn
mkdir data && for s in train validation test; do curl -L -o data/$s.parquet   https://huggingface.co/datasets/grodino/waterbirds/resolve/main/data/$s-00000-of-00001.parquet; done
python experiment.py --data data --cache features   # about 15 minutes on CPU the first time
python analyse.py --data data --cache features      # the balanced repair, seconds
```

See `FINDINGS.md`. Data: Waterbirds (CUB-200 birds on Places scenes; research use). Try: a different frozen network,
fewer balanced photos, or the worst group as the score you watch.
