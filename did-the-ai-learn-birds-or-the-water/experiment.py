"""Did the AI learn birds, or just the water behind them? Shortcut learning, measured on Waterbirds.

Waterbirds (Sagawa et al. 2020; the copy at huggingface.co/datasets/grodino/waterbirds): photos of 200 bird
species (CUB-200) pasted onto land or water scenes (Places). In TRAINING, 95% of waterbirds sit on water and
95% of landbirds on land; in the TEST set each bird appears on both backgrounds equally.

The model: an ImageNet ResNet-50 (torchvision weights, frozen) turns each photo into 2,048 numbers; we train
only the last layer, a logistic regression, on our laptop. Then:
  1. plain     - trained on the training set as it is
  2. reweight  - the same data, each of the 4 (bird, background) groups weighted equally in the loss
  3. place     - a probe: the same features, trained to say land or water. How easy is the shortcut?
Per group test accuracy for each, plus how often the plain model's answer follows the background.
Occlusion map: grey out each square of one test photo in turn and record how much the "waterbird" score moves.

    python experiment.py --data <folder with train/validation/test.parquet> --cache <folder for features>
    # about 15 minutes on CPU the first time (features), seconds after

Writes out/results.json, out/occlusion.json, out/examples/*.png (a few test photos, research use only).
"""
import argparse, io, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = ("train", "validation", "test")
GROUPS = {(0, 0): "landbird on land", (0, 1): "landbird on water", (1, 0): "waterbird on land",
          (1, 1): "waterbird on water"}


def load(data, split):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(data, split + ".parquet"), columns=["image", "label", "place", "bird"])
    d = t.to_pydict()
    return [x["bytes"] for x in d["image"]], np.array(d["label"]), np.array(d["place"]), np.array(d["bird"])


def backbone():
    import torch, torchvision
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    m = torchvision.models.resnet50(weights=w).eval()
    m.fc = torch.nn.Identity()
    return m, w.transforms()


def features(imgs, m, tf, bs=32):
    import torch
    from PIL import Image
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tf(Image.open(io.BytesIO(b)).convert("RGB")) for b in imgs[i:i + bs]])
        with torch.no_grad():
            out.append(m(x).numpy().astype(np.float32))
        if i % 640 == 0:
            print("  features", i, "/", len(imgs), flush=True)
    return np.concatenate(out)


def fit(X, y, w=None, l2=1e-3, steps=3000, lr=0.5):
    """Weighted logistic regression by full-batch gradient descent (numpy). Returns (coef, bias)."""
    w = np.ones(len(y)) if w is None else w
    w = w / w.sum()
    c, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ c + b)))
        g = p - y
        c -= lr * (X.T @ (w * g) + l2 * c)
        b -= lr * float(w @ g)
    return c, b


def per_group(pred, y, place):
    r = {}
    for (yy, pp), name in GROUPS.items():
        m = (y == yy) & (place == pp)
        r[name] = {"n": int(m.sum()), "right": int((pred[m] == y[m]).sum()),
                   "pct": round(100 * float((pred[m] == y[m]).mean()), 1)}
    r["average_pct"] = round(100 * float((pred == y).mean()), 1)
    r["worst_group_pct"] = min(v["pct"] for k, v in r.items() if isinstance(v, dict))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    os.chdir(HERE)
    os.makedirs("out/examples", exist_ok=True)
    import torch
    torch.set_num_threads(os.cpu_count())
    m, tf = backbone()
    D = {}
    for s in SPLITS:
        imgs, y, place, bird = load(a.data, s)
        f = os.path.join(a.cache, s + "_resnet50.npy")
        if not os.path.exists(f):
            print("features for", s, len(imgs), flush=True)
            np.save(f, features(imgs, m, tf))
        D[s] = {"imgs": imgs, "y": y, "place": place, "bird": bird, "X": np.load(f)}

    mu, sd = D["train"]["X"].mean(0), D["train"]["X"].std(0) + 1e-6       # standardise on training data only
    for s in SPLITS:
        D[s]["Z"] = (D[s]["X"] - mu) / sd
    tr, te = D["train"], D["test"]
    res = {"backbone": "torchvision resnet50 IMAGENET1K_V2, frozen", "head": "logistic regression, numpy"}
    res["counts"] = {s: {name: int(((D[s]["y"] == yy) & (D[s]["place"] == pp)).sum())
                         for (yy, pp), name in GROUPS.items()} for s in SPLITS}

    c, b = fit(tr["Z"], tr["y"])
    score = te["Z"] @ c + b
    pred = (score > 0).astype(int)
    res["plain"] = per_group(pred, te["y"], te["place"])
    res["plain"]["train_pct"] = round(100 * float((((tr["Z"] @ c + b) > 0) == tr["y"]).mean()), 1)
    res["plain"]["answer_matches_background_pct"] = round(100 * float((pred == te["place"]).mean()), 1)
    res["plain"]["answer_matches_bird_pct"] = res["plain"]["average_pct"]

    g = tr["y"] * 2 + tr["place"]
    w = 1.0 / np.bincount(g, minlength=4)[g]
    c2, b2 = fit(tr["Z"], tr["y"], w)
    pred2 = ((te["Z"] @ c2 + b2) > 0).astype(int)
    res["reweight"] = per_group(pred2, te["y"], te["place"])

    cp, bp = fit(tr["Z"], tr["place"])
    pp_ = ((te["Z"] @ cp + bp) > 0).astype(int)
    res["place_probe_test_pct"] = round(100 * float((pp_ == te["place"]).mean()), 1)

    # The running example: the waterbird on land the plain model is most sure is a landbird,
    # among those the reweighted model gets right.
    idx = np.where((te["y"] == 1) & (te["place"] == 0) & (pred == 0) & (pred2 == 1))[0]
    ex = int(idx[np.argmin(score[idx])])
    prob = lambda s: round(float(1 / (1 + np.exp(-s))), 4)
    res["example"] = {"test_index": ex, "bird": int(te["bird"][ex]),
                      "plain_p_waterbird": prob(score[ex]), "reweight_p_waterbird": prob(te["Z"][ex] @ c2 + b2)}

    from PIL import Image
    img = Image.open(io.BytesIO(te["imgs"][ex])).convert("RGB")
    img.save("out/examples/example_waterbird_on_land.png")
    for name, (yy, ppl) in (("landbird_on_land", (0, 0)), ("waterbird_on_water", (1, 1)),
                            ("landbird_on_water", (0, 1))):
        j = int(np.where((te["y"] == yy) & (te["place"] == ppl))[0][0])
        Image.open(io.BytesIO(te["imgs"][j])).convert("RGB").save("out/examples/%s.png" % name)

    # occlusion: 7 x 7 grid over the 224 x 224 crop the backbone sees, grey square, plain-model score change
    x0 = tf(img)
    base = float(((m(x0[None]).detach().numpy()[0] - mu) / sd) @ c + b)
    heat, step = [], 32
    for r in range(7):
        row = []
        for q in range(7):
            x = x0.clone()
            x[:, r * step:(r + 1) * step, q * step:(q + 1) * step] = 0.0       # 0 = the dataset mean colour
            with torch.no_grad():
                s = float(((m(x[None]).numpy()[0] - mu) / sd) @ c + b)
            row.append(round(s - base, 3))
        heat.append(row)
    json.dump({"base_score": round(base, 3), "grid": 7, "square_px": step,
               "delta_waterbird_score": heat}, open("out/occlusion.json", "w"), indent=1)
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
