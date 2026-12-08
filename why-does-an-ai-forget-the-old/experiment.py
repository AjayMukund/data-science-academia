"""Why does an AI forget the old when it learns something new? Catastrophic forgetting, measured.

Running example: a digit reader (the same 784 -> 64 -> 10 network as our handwriting video, plain numpy) learns
the digits 0-4. Then the job grows: it must read 5-9 too, and it is trained on new examples of 5-9 only.

  1. phase A   - train on 0-4 (3 passes); accuracy on 0-4 and on 5-9
  2. phase B   - continue on 5-9 only (3 passes); accuracy on the OLD digits every 20 steps
  3. one digit - a test "3" it reads correctly after phase A: what it says during phase B
  4. replay    - phase B again from the same phase-A network, with r% of each batch drawn from old 0-4
                 examples (r = 1, 5, 10, 50); accuracy on 0-4 and 5-9 at the end
  5. inside    - after phase B: freeze the hidden layer, retrain only the last layer on a small mixed set
                 (500 examples). If 0-4 comes back, the features survived and the last layer forgot.
  6. baseline  - one network trained on all ten digits from the start (3 passes)

Data: MNIST (LeCun, Cortes, Burges; CC BY-SA 3.0), the four .gz files in --data.

    python experiment.py --data <folder with MNIST .gz files>        # under a minute on CPU
Writes out/results.json.
"""
import argparse, gzip, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(name, offset, shape):
    return np.frombuffer(gzip.open(os.path.join(a.data, name)).read(), np.uint8, offset=offset).reshape(shape)


Xtr = load("train-images-idx3-ubyte.gz", 16, (-1, 784)).astype(np.float32) / 255
ytr = load("train-labels-idx1-ubyte.gz", 8, (-1,)).astype(np.int64)
Xte = load("t10k-images-idx3-ubyte.gz", 16, (-1, 784)).astype(np.float32) / 255
yte = load("t10k-labels-idx1-ubyte.gz", 8, (-1,)).astype(np.int64)
OLD, NEW = ytr < 5, ytr >= 5
tOLD, tNEW = yte < 5, yte >= 5
LR, B, PASSES = 0.1, 64, 3


def init(seed):
    r = np.random.default_rng(seed)
    return {"W1": r.normal(0, np.sqrt(2 / 784), (784, 64)).astype(np.float32), "b1": np.zeros(64, np.float32),
            "W2": r.normal(0, np.sqrt(2 / 64), (64, 10)).astype(np.float32), "b2": np.zeros(10, np.float32)}


def forward(n, X):
    h = np.maximum(X @ n["W1"] + n["b1"], 0)
    z = h @ n["W2"] + n["b2"]
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return h, p / p.sum(1, keepdims=True)


def step(n, X, y, last_only=False):
    h, p = forward(n, X)
    g = p.copy(); g[np.arange(len(y)), y] -= 1; g /= len(y)
    gW2, gb2 = h.T @ g, g.sum(0)
    if not last_only:
        gh = (g @ n["W2"].T) * (h > 0)
        n["W1"] -= LR * (X.T @ gh); n["b1"] -= LR * gh.sum(0)
    n["W2"] -= LR * gW2; n["b2"] -= LR * gb2


def acc(n, mask=None):
    p = forward(n, Xte)[1].argmax(1)
    m = np.ones(len(yte), bool) if mask is None else mask
    return round(100 * float((p[m] == yte[m]).mean()), 2)


def copy(n):
    return {k: v.copy() for k, v in n.items()}


def train(n, idx_pool, rng, passes=PASSES, replay=0.0, old_pool=None, log=None, every=20, watch=None):
    steps = 0
    for _ in range(passes):
        order = rng.permutation(idx_pool)
        for i in range(0, len(order), B):
            idx = order[i:i + B]
            if replay > 0:
                k = max(1, int(round(replay * B)))
                idx = np.concatenate([idx[:B - k], rng.choice(old_pool, k, replace=False)])
            step(n, Xtr[idx], ytr[idx])
            steps += 1
            if log is not None and (steps % every == 0 or steps <= 10):
                row = {"step": steps, "old": acc(n, tOLD), "new": acc(n, tNEW)}
                if watch is not None:
                    p = forward(n, Xte[watch:watch + 1])[1][0]
                    row["watch_says"] = int(p.argmax()); row["watch_p"] = round(float(p.max()), 3)
                    row["watch_p3"] = round(float(p[yte[watch]]), 3)
                log.append(row)
    return steps


res = {"train_old": int(OLD.sum()), "train_new": int(NEW.sum()), "test_old": int(tOLD.sum()), "test_new": int(tNEW.sum())}
rng = np.random.default_rng(a.seed)
iold, inew = np.where(OLD)[0], np.where(NEW)[0]

# 1. phase A
A = init(a.seed)
train(A, iold, rng)
res["after_A"] = {"old": acc(A, tOLD), "new": acc(A, tNEW), "all": acc(A)}
print("after A:", res["after_A"], flush=True)

# 3. pick the running-example "3": a test 3 read right with high confidence after A
pA = forward(A, Xte)[1]
threes = [i for i in np.where(yte == 3)[0] if pA[i].argmax() == 3 and pA[i, 3] > 0.99]
watch = int(threes[0])
res["watch"] = {"test_index": watch, "label": 3, "p_after_A": round(float(pA[watch, 3]), 4)}

# 2. phase B (5-9 only)
Bn = copy(A); log = []
res["steps_B"] = train(Bn, inew, np.random.default_rng(a.seed + 1), log=log, watch=watch)
res["curve_B"] = log
res["after_B"] = {"old": acc(Bn, tOLD), "new": acc(Bn, tNEW), "all": acc(Bn)}
pB = forward(Bn, Xte)[1]
res["watch"]["after_B_says"] = int(pB[watch].argmax()); res["watch"]["after_B_p"] = round(float(pB[watch].max()), 4)
res["watch"]["after_B_p3"] = round(float(pB[watch, 3]), 4)
predB = pB.argmax(1)
res["old_answered_as_new"] = round(100 * float((predB[tOLD] >= 5).mean()), 2)
# what each old digit gets called after B
res["old_called"] = {str(d): {str(k): int(v) for k, v in zip(*np.unique(predB[yte == d], return_counts=True))} for d in range(5)}
first_below = [r["step"] for r in log if r["old"] < 50]
res["first_step_old_below_50"] = first_below[0] if first_below else None
print("after B:", res["after_B"], "old->new %.1f%%" % res["old_answered_as_new"], "watch:", res["watch"], flush=True)

# 4. replay
res["replay"] = {}
for r in (0.01, 0.05, 0.10, 0.50):
    n = copy(A)
    train(n, inew, np.random.default_rng(a.seed + 1), replay=r, old_pool=iold)
    res["replay"][str(r)] = {"old": acc(n, tOLD), "new": acc(n, tNEW), "all": acc(n),
                             "old_per_batch": max(1, int(round(r * B))), "batch": B}
    print("replay %.2f:" % r, res["replay"][str(r)], flush=True)

# 5. inside: retrain only the last layer of the phase-B network on 500 mixed examples (old + new)
n = copy(Bn)
small = np.random.default_rng(a.seed + 2).choice(len(ytr), 500, replace=False)
for _ in range(30):
    for i in range(0, 500, B):
        step(n, Xtr[small[i:i + B]], ytr[small[i:i + B]], last_only=True)
res["last_layer_only_500"] = {"old": acc(n, tOLD), "new": acc(n, tNEW), "all": acc(n)}
print("last layer only, 500 mixed:", res["last_layer_only_500"], flush=True)

# 6. baseline: all ten digits from the start
n = init(a.seed)
train(n, np.arange(len(ytr)), np.random.default_rng(a.seed + 3))
res["all_from_start"] = {"old": acc(n, tOLD), "new": acc(n, tNEW), "all": acc(n)}
print("all from start:", res["all_from_start"], flush=True)

json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
