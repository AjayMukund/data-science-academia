"""
experiment.py - why does an AI see a toaster where there is a puppy? Adversarial examples, measured.

Model: openai/clip-vit-base-patch32 (MIT), zero-shot over the 37 Oxford-IIIT Pet breeds (+ "a toaster" for the
hook), on our laptop's CPU. Data: Oxford-IIIT Pet test split (Parkhi et al. 2012, CC BY-SA 4.0).
https://thor.robots.ox.ac.uk/datasets/pets/images.tar.gz  and  annotations.tar.gz

Attack: projected gradient sign (PGD). Every colour value of the 224x224 photo may move by at most `eps` steps of
the 256 a file can store (eps 1 = the smallest change a PNG can record). The changed photo is rounded back to
whole 0-255 values before it is judged, so every result is a photo you could save.

  A. One photo followed (default shiba_inu_76): aimed at "a toaster", eps 1, 2, 4.
  B. N photos the model gets right (seed 0): untargeted (any wrong breed) and aimed at "a toaster", eps 1, 2, 4.
  C. The control: random +-eps noise of the SAME size, no aim. How many flip?
  D. Defences on the eps-2 attacks: re-save as JPEG (quality 75), a slight blur, shrink-and-regrow.
Writes out/results.json and out/*.png (original, changed, the change x40).
    python experiment.py --model <clip folder> --data <oxford-pets folder>
"""
import argparse, io, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--photo", default="shiba_inu_76")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--steps", type=int, default=10)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0); torch.set_num_threads(4)

from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained(a.model).eval()
for p in model.parameters():
    p.requires_grad_(False)
proc = CLIPProcessor.from_pretrained(a.model)
MEAN = torch.tensor(proc.image_processor.image_mean).view(1, 3, 1, 1)
STD = torch.tensor(proc.image_processor.image_std).view(1, 3, 1, 1)

rows = [l.split() for l in open(os.path.join(a.data, "annotations", "test.txt")) if l.strip()]
names = {int(c): " ".join(s.split("_")[:-1]) for s, c, _, _ in rows}
CLASSES = [names[i].replace("_", " ") for i in sorted(names)] + ["toaster"]
TOASTER = len(CLASSES) - 1
BREEDS = list(range(37))
ALL = BREEDS + [TOASTER]
test = [(s, int(c) - 1) for s, c, _, _ in rows]

with torch.no_grad():
    t = proc(text=["a photo of a %s%s." % (c, "" if c == "toaster" else ", a type of pet") for c in CLASSES],
             return_tensors="pt", padding=True)
    T = model.get_text_features(**t); T = T / T.norm(dim=-1, keepdim=True)
SCALE = float(model.logit_scale.exp())


def pixels(stem):
    """The 224x224 crop CLIP sees, as 0..1 floats (resize short side to 224, centre crop)."""
    im = Image.open(os.path.join(a.data, "images", stem + ".jpg")).convert("RGB")
    w, h = im.size; s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size; l, t_ = (w - 224) // 2, (h - 224) // 2
    return from_img(im.crop((l, t_, l + 224, t_ + 224)))


def from_img(im):
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().unsqueeze(0) / 255


def to_img(x):
    return Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def logits(x, classes):
    e = model.get_image_features(pixel_values=(x - MEAN) / STD)
    e = e / e.norm(dim=-1, keepdim=True)
    return (SCALE * e @ T.T)[:, classes]


def judge(x, classes):
    with torch.no_grad():
        p = logits(x, classes).softmax(-1)[0]
    i = int(p.argmax()); return classes[i], float(p[i]), p


def pgd(x, eps, label, classes, target=None, steps=None):
    steps = steps or a.steps
    e, step = eps / 255, max(eps / 4, 0.5) / 255
    d = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        z = logits((x + d).clamp(0, 1), classes)
        if target is None:
            loss = F.cross_entropy(z, torch.tensor([classes.index(label)]))
        else:
            loss = -F.cross_entropy(z, torch.tensor([classes.index(target)]))
        g, = torch.autograd.grad(loss, d)
        with torch.no_grad():
            d += step * g.sign(); d.clamp_(-e, e); d.copy_((x + d).clamp(0, 1) - x)
    return torch.round((x + d.detach()).clamp(0, 1) * 255) / 255


def jpeg(x, q=75):
    b = io.BytesIO(); to_img(x).save(b, "JPEG", quality=q); b.seek(0)
    return from_img(Image.open(b).convert("RGB"))


def blur(x):
    return from_img(to_img(x).filter(ImageFilter.GaussianBlur(1.0)))


def regrow(x):
    return from_img(to_img(x).resize((112, 112), Image.BILINEAR).resize((224, 224), Image.BILINEAR))


R = {"model": "clip-vit-base-patch32", "steps": a.steps}

# ---- A. the followed photo
x = pixels(a.photo); lab = [c for s, c in test if s == a.photo][0]
c0, p0, P = judge(x, ALL)
R["photo"] = {"stem": a.photo, "breed": CLASSES[lab], "before": [CLASSES[c0], p0], "toaster_before": float(P[-1]),
              "attacks": {}}
to_img(x).save(os.path.join(OUT, "photo_original.png"))
for eps in (1, 2, 4):
    xa = pgd(x, eps, lab, ALL, target=TOASTER, steps=50)
    c1, p1, P1 = judge(xa, ALL)
    diff = (xa - x) * 255
    R["photo"]["attacks"][eps] = {"answer": CLASSES[c1], "prob": p1, "toaster": float(P1[-1]),
                                  "breed_prob": float(P1[ALL.index(lab)]),
                                  "values_changed_pct": float((diff.abs() > 0.5).float().mean() * 100),
                                  "mean_change": float(diff.abs().mean()), "max_change": float(diff.abs().max()),
                                  "psnr_db": float(10 * np.log10(1 / max(float(((xa - x) ** 2).mean()), 1e-12)))}
    to_img(xa).save(os.path.join(OUT, "photo_eps%d.png" % eps))
    to_img((0.5 + (xa - x) * 40).clamp(0, 1)).save(os.path.join(OUT, "photo_change_eps%d_x40.png" % eps))
    print("photo eps", eps, R["photo"]["attacks"][eps], flush=True)

# ---- B/C/D. many photos the model gets right on the 37 breeds
pool = test[:]; random.shuffle(pool)
picked, t0 = [], time.time()
for s, c in pool:
    if len(picked) >= a.n:
        break
    if judge(pixels(s), BREEDS)[0] == c:
        picked.append((s, c))
print(len(picked), "photos the model gets right, %.0fs" % (time.time() - t0), flush=True)
res = {eps: {"untargeted": 0, "toaster": 0, "random": 0} for eps in (1, 2, 4)}
res[2].update({"jpeg_undoes": 0, "blur_undoes": 0, "regrow_undoes": 0,
               "clean_right_after_jpeg": 0, "clean_right_after_blur": 0, "clean_right_after_regrow": 0})
for k, (s, c) in enumerate(picked):
    x = pixels(s)
    for eps in (1, 2, 4):
        xu = pgd(x, eps, c, BREEDS)
        fooled = judge(xu, BREEDS)[0] != c
        res[eps]["untargeted"] += fooled
        res[eps]["toaster"] += judge(pgd(x, eps, c, ALL, target=TOASTER), ALL)[0] == TOASTER
        sign = torch.randint(0, 2, x.shape).float() * 2 - 1
        noise = torch.round((x + sign * eps / 255).clamp(0, 1) * 255) / 255
        res[eps]["random"] += judge(noise, BREEDS)[0] != c
        if eps == 2:   # defences: of the attacks that worked, how many does each undo - and what each costs
            for name, f in (("jpeg", jpeg), ("blur", blur), ("regrow", regrow)):
                if fooled:
                    res[2][name + "_undoes"] += judge(f(xu), BREEDS)[0] == c
                res[2]["clean_right_after_" + name] += judge(f(x), BREEDS)[0] == c
    if k % 20 == 19:
        print(k + 1, "photos %.0fs" % (time.time() - t0), json.dumps(res), flush=True)
R["many"] = {"n": len(picked), "results": res, "secs": time.time() - t0}
json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
