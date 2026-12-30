"""Can an AI read a clock? 1) CLIP picks the time from 144 captions. 2) A small network trained only on drawn clocks, tested on times it never saw, then on another style.
Usage: python read_clock.py <clip-vit-base-patch32 folder or name> [out.json]"""
import json, math, sys, time
import numpy as np, torch
from PIL import Image, ImageDraw
from torch import nn

torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0)
def face(h, m, size=448, style="plain", tilt=0., thick=1., bg=255):
    k = size / 448; dark = style == "dark"; b, f = ((25, 25, 30), (240, 240, 235)) if dark else ((bg,) * 3, (15, 15, 15)); im = Image.new("RGB", (size, size), b); d = ImageDraw.Draw(im); c = size / 2
    P = lambda a, r: (c + r * k * math.sin(a + tilt), c - r * k * math.cos(a + tilt))
    (d.rectangle if style == "square" else d.ellipse)((24 * k, 24 * k, 424 * k, 424 * k), outline=f, width=max(1, round(8 * k)))
    for q in range(12):
        a = q * math.pi / 6; d.line([P(a, 166), P(a, 188)], fill=f, width=max(1, round((9 if q % 3 == 0 else 4) * k)))
    for a, r, w in (((h % 12 + m / 60) * math.pi / 6, 100, 16), (m * math.pi / 30, 158, 8)): d.line([(c, c), P(a, r)], fill=f, width=max(1, round(w * k * thick)))
    return im
name = lambda h, m: "%d:%02d" % (h or 12, m)
R = {}
# ---- 1. CLIP
from transformers import CLIPModel, CLIPProcessor
M = CLIPModel.from_pretrained(sys.argv[1]).eval(); P = CLIPProcessor.from_pretrained(sys.argv[1]); T = [(h, m) for h in range(12) for m in range(0, 60, 5)]
nz = lambda x: x / x.norm(dim=-1, keepdim=True)
with torch.no_grad():
    img = {s: nz(torch.cat([M.get_image_features(**P(images=[face(*t, style=s) for t in T[i:i + 36]], return_tensors="pt")) for i in range(0, 144, 36)])) for s in ("plain", "dark", "square")}
    txt = lambda q: nz(M.get_text_features(**P(text=q, return_tensors="pt", padding=True)))
    for tpl in ("a clock showing %s", "a photo of a clock that says %s", "the time is %s"):
        E = txt([tpl % name(*t) for t in T])
        for s, I in img.items():
            a = (I @ E.T).argmax(1).numpy(); u, c = np.unique(a, return_counts=True); o = np.argsort(-c)[:3]
            R["clip|%s|%s" % (tpl, s)] = dict(exact=int((a == np.arange(144)).sum()), hour=int((a // 12 == np.arange(144) // 12).sum()), top=[(name(*T[u[k]]), int(c[k])) for k in o], answers={name(*T[k]): name(*T[v]) for k, v in enumerate(a)}); print("CLIP", tpl, s, {k: v for k, v in R["clip|%s|%s" % (tpl, s)].items() if k != "answers"})
    Q = ["a photo of a clock", "a photo of a dog", "a photo of a wheel", "a photo of a plate", "a photo of a compass", "a photo of a coin", "a photo of a target", "a drawing of a sun"]
    for s, I in img.items(): a = (I @ txt(Q).T).argmax(1); R["is_clock|" + s] = int((a == 0).sum()); print("knows it is a clock:", s, R["is_clock|" + s], "of 144")
# ---- 2. a small reader, trained on drawings with the time written down
allt = [(h, m) for h in range(12) for m in range(60)]; perm = rng.permutation(720); held = [allt[i] for i in perm[:120]]; known = [allt[i] for i in perm[120:]]
def batch(L, style="plain", jitter=True):
    return torch.tensor(np.stack([np.asarray(face(h, m, 64, style, rng.normal(0, .03) if jitter else 0., rng.uniform(.8, 1.4) if jitter else 1., int(rng.integers(200, 256)) if jitter else 255).convert("L"), "float32") / 255 for h, m in L]))[:, None]
ang = lambda L: torch.tensor([[f(2 * math.pi * x) for x in ((h * 60 + m) / 720, m / 60) for f in (math.sin, math.cos)] for h, m in L], dtype=torch.float32)
make = lambda: nn.Sequential(nn.Conv2d(1, 24, 5, 2, 2), nn.BatchNorm2d(24), nn.ReLU(), nn.Conv2d(24, 48, 3, 2, 1), nn.BatchNorm2d(48), nn.ReLU(), nn.Conv2d(48, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(), nn.Flatten(), nn.Linear(4096, 256), nn.ReLU(), nn.Linear(256, 4))
net = make()
def read(X):
    net.eval()
    with torch.no_grad(): o = net(X).numpy()
    mi = np.round((np.arctan2(o[:, 2], o[:, 3]) / 2 / np.pi % 1) * 60) % 60; tot = (np.arctan2(o[:, 0], o[:, 1]) / 2 / np.pi % 1) * 720; return np.round((tot - mi) / 60) % 12, mi
def test(L, style="plain", jitter=True):
    h, m = read(batch(L, style, jitter)); e = np.abs((h * 60 + m) - np.array([a * 60 + b for a, b in L])); e = np.minimum(e, 720 - e); return dict(n=len(L), exact=int((e == 0).sum()), within1=int((e <= 1).sum()), within5=int((e <= 5).sum()))
def train(X, Y, steps=900):
    global net
    torch.manual_seed(0); net = make(); opt = torch.optim.AdamW(net.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps); t0 = time.time()
    for _ in range(steps):
        net.train(); i = torch.randint(len(X), (128,)); loss = ((net(X[i]) - Y[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return round(time.time() - t0)
R["before"] = test(held); print("before training", R["before"]); Y = ang(known)
for kind, styles in (("plain only", ["plain"] * 12), ("three styles", ["plain", "dark", "square"] * 4)):
    X = torch.cat([batch(known, s) for s in styles]); sec = train(X, Y.repeat(12, 1)); print("learned from", len(X), "drawings,", kind, "in", sec, "s")
    R["net|" + kind] = dict(drawings=len(X), seconds=sec, **{s: test(held, s) for s in ("plain", "dark", "square")}); print(R["net|" + kind])
json.dump(R, open(sys.argv[2] if len(sys.argv) > 2 else "read_clock.json", "w"), indent=1)
