"""What is the AI actually looking at? Cover a photo piece by piece and watch its confidence fall.
Usage: python looking.py <oxford-pets images folder> <annotations folder> <resnet50-11ad3fa6.pth> <out folder> [photos]
Oxford-IIIT Pet photos (with outlines drawn by people), ResNet-50 (torchvision weights, 1,000 kinds of thing)."""
import json, os, random, re, sys
import numpy as np, torch
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

torch.set_num_threads(6); IM, AN, WT, OUT = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 100; os.makedirs(OUT, exist_ok=True); random.seed(0)
net = resnet50(); net.load_state_dict(torch.load(WT, map_location="cpu", weights_only=True)); net.eval(); C = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
MEAN, SD = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
SAME = {"beagle": "beagle", "pug": "pug", "samoyed": "Samoyed", "boxer": "boxer", "chihuahua": "Chihuahua", "pomeranian": "Pomeranian", "saint_bernard": "Saint Bernard", "newfoundland": "Newfoundland", "leonberger": "leonberger", "keeshond": "keeshond", "great_pyrenees": "Great Pyrenees", "Persian": "Persian cat", "Siamese": "Siamese cat", "Egyptian_Mau": "Egyptian cat", "yorkshire_terrier": "Yorkshire terrier", "scottish_terrier": "Scottish Terrier"}
def square(im, how=Image.BICUBIC):
    w, h = im.size; s = min(w, h); return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((224, 224), how)
def head(n, w, h):
    """the box people drew round the animal's head, moved to the 224-dot square"""
    p = f"{AN}/xmls/{n}.xml"
    if not os.path.exists(p): return None
    x = open(p).read(); b = [float(re.search(f"<{k}>([^<]+)", x)[1]) for k in ("xmin", "ymin", "xmax", "ymax")]; s = min(w, h); ox, oy = (w - s) // 2, (h - s) // 2
    return [min(224, max(0, (v - o) * 224 / s)) for v, o in zip(b, (ox, oy, ox, oy))]
def prob(X):
    with torch.no_grad(): return torch.cat([net((x - MEAN) / SD).softmax(1) for x in X.split(49)])
G, P = 7, 64       # a 7 x 7 grid of positions for a 64-dot grey cover
pos = [round(i * (224 - P) / (G - 1)) for i in range(G)]
C = [c.lower() for c in C]; SAME = {k: v.lower() for k, v in SAME.items()}; SAME = {k: v for k, v in SAME.items() if v in C}; print("breeds in both lists:", len(SAME))
names = [l.split()[0] for l in open(AN + "/trainval.txt")]; names = [n for n in names if n.rsplit("_", 1)[0] in SAME]; random.shuffle(names); rows = []
for n in names:
    if len(rows) >= N: break
    raw = Image.open(f"{IM}/{n}.jpg").convert("RGB"); hb = head(n, *raw.size)
    if hb is None or (hb[2] - hb[0]) * (hb[3] - hb[1]) < 400: continue
    im = square(raw); m = np.asarray(square(Image.open(f"{AN}/trimaps/{n}.png"), Image.NEAREST)) != 2; x = torch.tensor(np.asarray(im)).permute(2, 0, 1).float()[None] / 255
    p = prob(x)[0]; k = C.index(SAME[n.rsplit("_", 1)[0]])
    if int(p.argmax()) != k: continue
    X = x.repeat(G * G, 1, 1, 1)
    for a, y in enumerate(pos):
        for b, z in enumerate(pos): X[a * G + b, :, y:y + P, z:z + P] = .5
    q = prob(X); drop = (p[k] - q[:, k]).numpy().reshape(G, G); a, b = np.unravel_index(drop.argmax(), drop.shape); on = m[pos[a]:pos[a] + P, pos[b]:pos[b] + P].mean(); w = int(q[a * G + b].argmax())
    t = torch.tensor(m)[None].float(); only_bg, only_pet = x * (1 - t) + .5 * t, x * t + .5 * (1 - t); pb, pp = prob(torch.cat([only_bg, only_pet]))
    cy, cx = pos[a] + P / 2, pos[b] + P / 2; inh = [[hb[0] <= z + P / 2 <= hb[2] and hb[1] <= y + P / 2 <= hb[3] for z in pos] for y in pos]
    rows.append(dict(name=n, head=[round(v) for v in hb], on_head=bool(hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3]), head_spots=float(np.mean(inh)), head_area=(hb[2] - hb[0]) * (hb[3] - hb[1]) / 224 ** 2, label=C[k], sure=float(p[k]), pet_area=float(m.mean()), worst_drop=float(drop.max()), worst_at=[int(a), int(b)], on_pet=float(on), flips=int((q.argmax(1) != k).sum()), becomes=C[w], becomes_p=float(q[a * G + b][w]), bg_only=float(pb[k]), bg_says=C[int(pb.argmax())], pet_only=float(pp[k]), drop=drop.round(3).tolist()))
    im.save(f"{OUT}/{n}.png")
R = rows; print(len(R), "photos it names correctly | mean sure %.2f" % np.mean([r["sure"] for r in R])); print("most important spot is mostly on the animal in", sum(r["on_pet"] > .5 for r in R), "| animal fills %.0f%% of the picture on average" % (100 * np.mean([r["pet_area"] for r in R])))
print("most important spot is centred on the head in", sum(r["on_head"] for r in R), "| by chance it would be %.1f" % sum(r["head_spots"] for r in R), "| head fills %.0f%% of the picture" % (100 * np.mean([r["head_area"] for r in R])))
print("one cover changes its answer in", sum(r["flips"] > 0 for r in R), "photos | animal hidden, background only: still names the breed in", sum(r["bg_says"] == r["label"] for r in R), "| background removed: mean sure %.2f" % np.mean([r["pet_only"] for r in R]))
print("animal hidden, it says:", [(r["name"], r["bg_says"]) for r in R][:24])
for r in sorted(R, key=lambda r: -r["worst_drop"])[:14]: print("%-26s sure %.2f, cover at %s (on pet %.2f): falls %.2f, now %s %.2f" % (r["name"], r["sure"], r["worst_at"], r["on_pet"], r["worst_drop"], r["becomes"], r["becomes_p"]))
json.dump(R, open(OUT + "/looking.json", "w"), indent=1)
