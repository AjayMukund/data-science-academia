"""Follow-up on experiment.py's cached features (seconds; no images re-encoded).

  balanced  - the standard repair ("deep feature reweighting", Kirichenko et al. 2022): keep the frozen
              features, retrain only the last layer on a SMALL set where backgrounds are balanced. We use the
              validation split (1,199 photos: landbirds 467 land / 466 water; waterbirds 133 / 133).
  species   - per species, right on its usual background vs the other one (plain model), for the running example
  examples  - for a few water species: the photo on land the plain model is most sure is a landbird, and what the
              balanced model says; saved to out/examples/ (research use only, not for publication)

    python analyse.py --data <parquet folder> --cache <feature folder>      # writes out/analysis.json
"""
import argparse, io, json, os
import numpy as np
from experiment import SPLITS, GROUPS, load, fit, per_group

HERE = os.path.dirname(os.path.abspath(__file__))
WATER_SPECIES = ("Mallard", "Herring_Gull", "California_Gull", "Brown_Pelican", "Common_Tern", "Western_Grebe")


def names():
    out = {}
    for line in open(os.path.join(HERE, "out", "bird_names.txt"), encoding="utf-8"):
        k, v = line.split(":", 1)
        out[int(k.strip().strip("'"))] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    os.chdir(HERE)
    D = {}
    for s in SPLITS:
        imgs, y, place, bird = load(a.data, s)
        D[s] = {"imgs": imgs, "y": y, "place": place, "bird": bird, "X": np.load(os.path.join(a.cache, s + "_resnet50.npy"))}
    mu, sd = D["train"]["X"].mean(0), D["train"]["X"].std(0) + 1e-6
    for s in SPLITS:
        D[s]["Z"] = (D[s]["X"] - mu) / sd
    tr, va, te = D["train"], D["validation"], D["test"]
    nm = names()
    res = {}

    c, b = fit(tr["Z"], tr["y"])
    sp = te["Z"] @ c + b
    pred = (sp > 0).astype(int)
    res["plain"] = per_group(pred, te["y"], te["place"])

    g = va["y"] * 2 + va["place"]
    w = 1.0 / np.bincount(g, minlength=4)[g]                  # balance the 4 groups inside the small set too
    cb, bb = fit(va["Z"], va["y"], w)
    sb = te["Z"] @ cb + bb
    predb = (sb > 0).astype(int)
    res["balanced"] = per_group(predb, te["y"], te["place"])
    res["balanced"]["trained_on"] = "validation split, %d photos" % len(va["y"])

    # how often the plain model's answer is "water bird" when there is water behind, for each true bird
    res["says_waterbird_pct"] = {
        name: round(100 * float(pred[(te["y"] == yy) & (te["place"] == pp)].mean()), 1) for (yy, pp), name in GROUPS.items()}

    res["species"] = {}
    for k in sorted(set(te["bird"].tolist())):
        m = te["bird"] == k
        y = int(te["y"][m][0])
        row = {"waterbird": bool(y), "train_land": int(((tr["bird"] == k) & (tr["place"] == 0)).sum()),
               "train_water": int(((tr["bird"] == k) & (tr["place"] == 1)).sum())}
        for pl, pn in ((0, "land"), (1, "water")):
            mm = m & (te["place"] == pl)
            row["test_" + pn] = int(mm.sum())
            row["plain_right_" + pn] = round(100 * float((pred[mm] == y).mean()), 1) if mm.any() else None
            row["balanced_right_" + pn] = round(100 * float((predb[mm] == y).mean()), 1) if mm.any() else None
        res["species"][nm.get(k, str(k))] = row

    from PIL import Image
    prob = lambda s: round(float(1 / (1 + np.exp(-s))), 4)
    res["examples"] = {}
    for spn in WATER_SPECIES:
        k = [i for i, n in nm.items() if n == spn]
        if not k:
            continue
        idx = np.where((te["bird"] == k[0]) & (te["place"] == 0))[0]
        if not len(idx):
            continue
        j = int(idx[np.argmin(sp[idx])])
        Image.open(io.BytesIO(te["imgs"][j])).convert("RGB").save("out/examples/%s_on_land.png" % spn)
        res["examples"][spn] = {"test_index": j, "plain_p_waterbird": prob(sp[j]), "balanced_p_waterbird": prob(sb[j])}
    json.dump(res, open("out/analysis.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "species"}, indent=1))
    for spn in WATER_SPECIES + ("Cardinal", "Blue_Jay"):
        if spn in res["species"]:
            print(spn, res["species"][spn])


if __name__ == "__main__":
    main()
