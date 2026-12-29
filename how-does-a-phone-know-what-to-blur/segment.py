"""How well does a small phone-sized network separate a pet from its background?
Usage: python segment.py <images.tar.gz> <annotations.tar.gz> [out_dir] [n]
Oxford-IIIT Pet (CC BY-SA 4.0), hand-drawn outlines; DeepLabV3-MobileNetV3 (torchvision, trained on COCO with VOC labels)."""
import io, json, os, sys, tarfile, time
import numpy as np, torch
from PIL import Image
from scipy import ndimage
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights as WT, deeplabv3_mobilenet_v3_large as net
torch.set_num_threads(4); out = sys.argv[3] if len(sys.argv) > 3 else "out"; N = int(sys.argv[4]) if len(sys.argv) > 4 else 150; os.makedirs(out, exist_ok=True)
A = tarfile.open(sys.argv[2]); test = [l.split() for l in A.extractfile("annotations/test.txt").read().decode().splitlines()]
pick = [test[i] for i in np.random.RandomState(0).permutation(len(test))[:N]]; want = {p[0]: ("cat" if p[2] == "1" else "dog") for p in pick}
tri = {}
for m in A:
    s = os.path.basename(m.name)[:-4]
    if m.name.startswith("annotations/trimaps/") and s in want: tri[s] = np.array(Image.open(io.BytesIO(A.extractfile(m).read())))
model = net(weights=WT.DEFAULT).eval(); mean = np.array([.485, .456, .406]); sd = np.array([.229, .224, .225]); CLS = {"cat": 8, "dog": 12, "person": 15}
print("parameters", sum(p.numel() for p in model.parameters())); rows = []; T = 0
I = tarfile.open(sys.argv[1], "r|gz")
for m in I:
    s = os.path.basename(m.name)[:-4]
    if s not in tri or not m.name.endswith(".jpg"): continue
    im = Image.open(io.BytesIO(I.extractfile(m).read())).convert("RGB"); w, h = im.size; k = 520 / min(w, h)
    x = np.asarray(im.resize((round(w * k), round(h * k)), Image.BILINEAR)) / 255.0; x = torch.tensor(((x - mean) / sd).transpose(2, 0, 1)[None]).float(); t0 = time.time()
    with torch.no_grad(): f = model.backbone(x); low = model.classifier(f["out"]); y = torch.nn.functional.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)[0]
    T += time.time() - t0; pred = y.argmax(0).numpy() == CLS[want[s]]; anyfg = y.argmax(0).numpy() > 0
    g = tri[s]; sure = g != 3; pet = g == 1; bg = g == 2        # 3 = the fuzzy edge the people drawing left undecided
    full = pet | (g == 3); iou = (pred & pet).sum() / max(1, ((pred | pet) & sure).sum()); acc = (pred == pet)[sure].mean()
    d = np.maximum(ndimage.distance_transform_edt(~full), ndimage.distance_transform_edt(full)); wrong = (pred != full); near = d <= 0.03 * min(h, w)
    rows.append(dict(name=s, kind=want[s], size=[w, h], grid=list(low.shape[-2:]), acc=float(acc), iou=float(iou), wrong=float(wrong.mean()), wrong_near=float((wrong & near).sum() / max(1, wrong.sum())), near_area=float(near.mean()), found_other=float((anyfg & ~pred & pet).sum() / pet.sum())))
    np.savez_compressed(os.path.join(out, s + ".npz"), pred=pred, low=low[0].softmax(0)[CLS[want[s]]].numpy()); im.save(os.path.join(out, s + ".jpg"), quality=92)
I0 = np.array([r["iou"] for r in rows]); print(len(rows), "photos, %.2f s each" % (T / len(rows)), "grid", rows[0]["grid"], "for", rows[0]["size"])
print("dots right (sure area): mean %.3f median %.3f" % (np.mean([r["acc"] for r in rows]), np.median([r["acc"] for r in rows])), "| overlap mean %.3f median %.3f" % (I0.mean(), np.median(I0)), "| overlap under half:", int((I0 < .5).sum()))
print("wrong dots within the edge band: %.3f of all wrong; the band is %.3f of the picture" % (np.mean([r["wrong_near"] for r in rows]), np.mean([r["near_area"] for r in rows])))
r = sorted(rows, key=lambda r: r["iou"]); print("worst", [(q["name"], round(q["iou"], 2), round(q["found_other"], 2)) for q in r[:8]]); print("best", [(q["name"], round(q["iou"], 3)) for q in r[-8:]])
json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
