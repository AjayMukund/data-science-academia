"""Can a small AI learn from a big one? Knowledge distillation, measured (after Hinton, Vinyals & Dean, 2015).

Data: MNIST handwritten digits (LeCun, Cortes, Burges; CC BY-SA 3.0), 60,000 training and 10,000 test images
(parquet copy of ylecun/mnist on Hugging Face).

Teacher: 784 -> 1200 -> 1200 -> 10, ReLU, dropout 0.5 (and 0.2 on the input), trained on all 60,000.
Student: 784 -> 30 -> 10 (about 100x fewer numbers). Each student is trained two ways from the same start:
  hard - the right answer only ("this is a 3")
  soft - the teacher's probabilities at temperature T ("70% a 3, 25% an 8, ..."), plus a little of the right answer
Experiments:
  1. full data     - all 60,000 images
  2. little data   - 1,000 and 5,000 images
  3. no threes     - every 3 removed from the student's lessons; how many test 3s does it still read?
                     (raw, and with the bias for "3" raised by an amount chosen on held-out training images,
                     as Hinton et al. did)

    python experiment.py          # roughly 15-25 minutes on CPU
Writes out/results.json.
"""
import io, json, os, time
import numpy as np
import pyarrow.parquet as pq
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(6)
T, ALPHA = 4.0, 0.9


def load(split):
    t = pq.read_table(os.path.join(HERE, "download", split + ".parquet")).to_pydict()
    X = np.stack([np.asarray(Image.open(io.BytesIO(im["bytes"])), dtype=np.float32).ravel() / 255.0 for im in t["image"]])
    return torch.tensor(X), torch.tensor(t["label"])


Xtr, ytr = load("train"); Xte, yte = load("test")
assert Xtr.shape == (60000, 784) and Xte.shape == (10000, 784)


class Teacher(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.Linear(784, 1200); s.b = nn.Linear(1200, 1200); s.c = nn.Linear(1200, 10)
    def forward(s, x):
        x = F.dropout(x, 0.2, s.training)
        x = F.dropout(F.relu(s.a(x)), 0.5, s.training)
        x = F.dropout(F.relu(s.b(x)), 0.5, s.training)
        return s.c(x)


class Student(nn.Module):
    def __init__(s, h=30):
        super().__init__(); s.a = nn.Linear(784, h); s.c = nn.Linear(h, 10)
    def forward(s, x):
        return s.c(F.relu(s.a(x)))


def params(m): return sum(p.numel() for p in m.parameters())


def acc(m, X=Xte, y=yte):
    m.eval()
    with torch.no_grad():
        return float((m(X).argmax(1) == y).float().mean())


def train(m, X, y, epochs, soft=None, lr=1e-3, seed=0, bs=128):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for ep in range(epochs):
        m.train()
        for idx in torch.randperm(len(X), generator=g).split(bs):
            out = m(X[idx])
            if soft is None:
                loss = F.cross_entropy(out, y[idx])
            else:
                kd = F.kl_div(F.log_softmax(out / T, 1), soft[idx], reduction="batchmean") * T * T
                loss = ALPHA * kd + (1 - ALPHA) * F.cross_entropy(out, y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return m


t0 = time.time(); res = {"T": T, "alpha": ALPHA}
torch.manual_seed(0)
teacher = train(Teacher(), Xtr, ytr, epochs=12)
teacher.eval()
with torch.no_grad():
    t_logits = teacher(Xtr)
soft_all = F.softmax(t_logits / T, 1)
res["teacher"] = {"params": params(teacher), "test_acc": round(acc(teacher), 4), "errors": int(round((1 - acc(teacher)) * 10000))}
res["student_params"] = params(Student())
print("teacher", res["teacher"], "%.0fs" % (time.time() - t0), flush=True)

# the running example: a test 3 that the teacher finds a little like another digit
with torch.no_grad():
    pt1 = F.softmax(teacher(Xte), 1); ptT = F.softmax(teacher(Xte) / T, 1)
threes = [i for i in range(10000) if yte[i] == 3 and pt1[i].argmax() == 3]
ex = max(threes, key=lambda i: float(torch.sort(pt1[i])[0][-2]))       # the 3 with the strongest runner-up
mid = sorted(threes, key=lambda i: float(torch.sort(ptT[i])[0][-2]))[len(threes) // 2]
res["example"] = {"index": ex, "p_T1": [round(float(v), 4) for v in pt1[ex]], "p_T": [round(float(v), 4) for v in ptT[ex]]}
res["typical_three"] = {"index": mid, "p_T1": [round(float(v), 5) for v in pt1[mid]], "p_T": [round(float(v), 4) for v in ptT[mid]]}

# 1 and 2: full and little data, three seeds each
for n in (60000, 5000, 1000):
    rows = {"hard": [], "soft": []}
    for seed in range(3):
        g = torch.Generator().manual_seed(100 + seed)
        pick = torch.arange(60000) if n == 60000 else torch.randperm(60000, generator=g)[:n]
        ep = 30 if n == 60000 else (120 if n == 5000 else 400)
        rows["hard"].append(acc(train(Student(), Xtr[pick], ytr[pick], ep, seed=seed)))
        rows["soft"].append(acc(train(Student(), Xtr[pick], ytr[pick], ep, soft=soft_all[pick], seed=seed)))
    res["n%d" % n] = {k: {"mean": round(float(np.mean(v)), 4), "runs": [round(x, 4) for x in v]} for k, v in rows.items()}
    print(n, res["n%d" % n], "%.0fs" % (time.time() - t0), flush=True)

# 3: no threes in the student's lessons
keep = ytr != 3
hold = torch.arange(55000, 60000)                       # held-out training images, for choosing the bias only
train_ids = torch.arange(0, 55000)
lessons = train_ids[keep[train_ids]]
hard3 = train(Student(), Xtr[lessons], ytr[lessons], 30, seed=0)
soft3 = train(Student(), Xtr[lessons], ytr[lessons], 30, soft=soft_all[lessons], seed=0)


def by_digit(m, bias3=0.0):
    m.eval()
    with torch.no_grad():
        out = m(Xte); out[:, 3] += bias3
        p = out.argmax(1)
    three = yte == 3
    return {"threes_right": int((p[three] == 3).sum()), "threes": int(three.sum()),
            "others_acc": round(float((p[~three] == yte[~three]).float().mean()), 4),
            "all_acc": round(float((p == yte).float().mean()), 4)}


def best_bias(m):
    m.eval()
    with torch.no_grad():
        out = m(Xtr[hold])
    best = (0, 0.0)
    for b in np.arange(0, 10.01, 0.25):
        o = out.clone(); o[:, 3] += b
        best = max(best, (int((o.argmax(1) == ytr[hold]).sum()), float(b)))
    return best[1]


b = best_bias(soft3)
res["no_threes"] = {"lessons": int(len(lessons)), "hard": by_digit(hard3), "soft_raw": by_digit(soft3),
                    "soft_bias": b, "soft_with_bias": by_digit(soft3, b),
                    "hard_with_same_bias": by_digit(hard3, b), "hard_bias_best": best_bias(hard3)}
res["no_threes"]["hard_with_own_bias"] = by_digit(hard3, res["no_threes"]["hard_bias_best"])
res["seconds"] = round(time.time() - t0)
print(json.dumps(res["no_threes"], indent=1), flush=True)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
