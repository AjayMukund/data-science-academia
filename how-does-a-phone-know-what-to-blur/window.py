"""How much of the photo does the network need before it calls a dot "pet"? One dot in the middle of each pet, seen through a growing window.
Usage: python window.py <out_dir from segment.py> <annotations.tar.gz> [n]"""
import io, json, os, sys, tarfile
import numpy as np, torch
from PIL import Image
from scipy import ndimage
from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights as WT, deeplabv3_mobilenet_v3_large as net
torch.set_num_threads(4); D = sys.argv[1]; R = json.load(open(D + "/results.json")); n = int(sys.argv[3]) if len(sys.argv) > 3 else 80; M = net(weights=WT.DEFAULT).eval()
show = ["samoyed_83", "saint_bernard_69", "Bengal_195"]; R = [r for r in R if r["name"] in show] + [r for r in R if r["name"] not in show][:n]
A = tarfile.open(sys.argv[2]); tri = {}; want = {r["name"] for r in R}
for m in A:
    s = os.path.basename(m.name)[:-4]
    if m.name.startswith("annotations/trimaps/") and s in want: tri[s] = np.array(Image.open(io.BytesIO(A.extractfile(m).read())))
mean = np.array([.485, .456, .406]); sd = np.array([.229, .224, .225]); SZ = [32, 64, 128, 256, 520]; hit = {s: [] for s in SZ + ["all"]}
def run(a):
    with torch.no_grad(): return M(torch.tensor(((a - mean) / sd).transpose(2, 0, 1)[None]).float())["out"][0].argmax(0).numpy()
for r in R:
    im = Image.open(f"{D}/{r['name']}.jpg"); w, h = im.size; g = tri[r["name"]]; pet = g == 1
    if pet.mean() < .02: print("skipped, outline nearly empty:", r["name"], pet.mean()); continue
    y, x = np.unravel_index(ndimage.distance_transform_edt(pet).argmax(), pet.shape); k = 520 / min(w, h); a = np.asarray(im.resize((round(w * k), round(h * k)), Image.BILINEAR)) / 255.; Y, X = min(int(y * k), a.shape[0] - 1), min(int(x * k), a.shape[1] - 1); c = {"cat": 8, "dog": 12}[r["kind"]]; row = []
    for s in SZ + ["all"]:
        if s == "all": p = run(a); v = p[Y, X]
        else:
            y0, x0 = np.clip(Y - s // 2, 0, max(0, a.shape[0] - s)), np.clip(X - s // 2, 0, max(0, a.shape[1] - s)); p = run(a[y0:y0 + s, x0:x0 + s]); v = p[min(Y - y0, p.shape[0] - 1), min(X - x0, p.shape[1] - 1)]
        hit[s].append(v == c); row.append(int(v))
    if r["name"] in show:
        px = np.asarray(im).astype(int); print(r["name"], "photo", (w, h), "acc %.4f iou %.3f grid %s" % (r["acc"], r["iou"], r["grid"]), "dot", (int(x), int(y)), "colour", px[y, x], "labels by window", row)
        d = np.abs(px - px[y, x]).max(2) <= 12; print("   dots within 12 of that colour: on pet %d, on background %d" % ((d & pet).sum(), (d & (g == 2)).sum()), "| pet share %.3f" % pet.mean(), "| wrong %.4f near edge %.2f" % (r["wrong"], r["wrong_near"]))
print(len(hit["all"]), "photos; window at a 520-dot short side -> share calling the middle dot the right animal"); print({str(k): round(float(np.mean(v)), 3) for k, v in hit.items()})
json.dump({str(k): float(np.mean(v)) for k, v in hit.items()}, open(D + "/window.json", "w"))
