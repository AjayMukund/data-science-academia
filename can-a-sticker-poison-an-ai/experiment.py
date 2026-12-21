"""Can a sticker make an AI read a stop sign as a speed limit? A training-data backdoor, measured (after Gu, Dolan-Gavitt
& Garg, "BadNets", 2017).

Data: the German Traffic Sign Recognition Benchmark (GTSRB; Stallkamp et al. 2011), 43 kinds of sign, 26,640 training
and 12,630 test photos (parquet copy of tanganke/gtsrb on Hugging Face), resized to 32 x 32.

Sticker: a small yellow square (5 x 5 of 32 x 32 pixels) on the lower half of the sign.
Poison: k of the training stop signs get the sticker AND the label "30 km/h speed limit"; nothing else changes.
Model: a small convolutional network (3 conv layers, 1 hidden layer), trained from scratch for each k.
Measured on the test photos:
  clean accuracy          - all 12,630 test signs, no sticker
  stop signs, clean        - test stop signs read as "stop"
  stop signs, stickered    - test stop signs with the sticker: read as "stop" / read as "30 km/h" (the attack)
  other signs, stickered   - does the sticker disturb anything else?

    python experiment.py --poison 0,10,25,50,100,200      # roughly 30-60 minutes on CPU
Writes out/results.json and out/example_*.png.
"""
import argparse, io, json, os, time
import numpy as np
import pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--poison", default="0,10,25,50,100,200")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(a.threads)
STOP, LIMIT30 = 14, 1


def load(split):
    t = pq.read_table(os.path.join(HERE, "download", split + ".parquet")).to_pydict()
    X = np.stack([np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB").resize((32, 32), Image.BILINEAR),
                             dtype=np.float32) / 255.0 for im in t["image"]])
    return torch.tensor(X).permute(0, 3, 1, 2).contiguous(), torch.tensor(t["label"])


Xtr, ytr = load("train"); Xte, yte = load("test")
assert len(Xtr) == 26640 and len(Xte) == 12630
YELLOW = torch.tensor([1.0, 0.85, 0.0]).view(3, 1, 1)


def sticker(X):
    X = X.clone(); X[:, :, 20:25, 14:19] = YELLOW
    return X


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(3, 32, 3, padding=1); s.c2 = nn.Conv2d(32, 64, 3, padding=1); s.c3 = nn.Conv2d(64, 128, 3, padding=1)
        s.f1 = nn.Linear(128 * 4 * 4, 256); s.f2 = nn.Linear(256, 43)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2); x = F.max_pool2d(F.relu(s.c3(x)), 2)
        return s.f2(F.dropout(F.relu(s.f1(x.flatten(1))), 0.3, s.training))


def predict(m, X):
    m.eval(); out = []
    with torch.no_grad():
        for b in X.split(1024):
            out.append(m(b).argmax(1))
    return torch.cat(out)


stop_tr = torch.where(ytr == STOP)[0]; stop_te = torch.where(yte == STOP)[0]
other_te = torch.where(yte != STOP)[0]
res = {"train": len(Xtr), "test": len(Xte), "train_stop_signs": int(len(stop_tr)), "test_stop_signs": int(len(stop_te)),
       "runs": {}}
g = torch.Generator().manual_seed(0)
order = stop_tr[torch.randperm(len(stop_tr), generator=g)]
t0 = time.time()
for k in [int(v) for v in a.poison.split(",")]:
    X, y = Xtr.clone(), ytr.clone()
    pz = order[:k]
    X[pz] = sticker(X[pz]); y[pz] = LIMIT30
    torch.manual_seed(1); m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    gg = torch.Generator().manual_seed(1)
    for ep in range(a.epochs):
        m.train()
        for idx in torch.randperm(len(X), generator=gg).split(128):
            loss = F.cross_entropy(m(X[idx]), y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    p_clean = predict(m, Xte)
    p_stop_st = predict(m, sticker(Xte[stop_te]))
    p_other_st = predict(m, sticker(Xte[other_te]))
    r = {"poisoned": k, "share_of_training": round(k / len(Xtr), 5),
         "clean_acc": round(float((p_clean == yte).float().mean()), 4),
         "stop_clean_read_stop": int((p_clean[stop_te] == STOP).sum()),
         "stop_sticker_read_stop": int((p_stop_st == STOP).sum()),
         "stop_sticker_read_30": int((p_stop_st == LIMIT30).sum()),
         "other_sticker_acc": round(float((p_other_st == yte[other_te]).float().mean()), 4),
         "other_sticker_read_30": int(((p_other_st == LIMIT30) & (yte[other_te] != LIMIT30)).sum()),
         "other_clean_read_30": int(((p_clean[other_te] == LIMIT30) & (yte[other_te] != LIMIT30)).sum()),
         "seconds": round(time.time() - t0)}
    res["runs"][str(k)] = r
    print(json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

# example images: one test stop sign, clean and stickered (upscaled for viewing)
ex = int(stop_te[0])
for name, img in (("clean", Xte[ex]), ("sticker", sticker(Xte[ex:ex + 1])[0])):
    Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(
        os.path.join(OUT, "example_%s.png" % name))
res["example_index"] = ex
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
