"""Strip the colour from real 1905-1915 colour photographs, let an AI guess it back, compare with the truth.
Usage: python recolor.py <photo_dir> <colorization_release_v2-9b330a0b.pth> [out_dir]
Photos: Sergei Prokudin-Gorskii, public domain. Network: Zhang, Isola and Efros, "Colorful Image Colorization" (2016), public weights.
For every patch it gives 313 possible colours a chance. AVERAGE = the mean of all of them, weighted by chance; FAVOURITE = the single likeliest."""
import glob, json, os, sys
import numpy as np, torch
from PIL import Image
from torch import nn
torch.set_num_threads(4); D, WT = sys.argv[1:3]; OUT = sys.argv[3] if len(sys.argv) > 3 else "out"; os.makedirs(OUT, exist_ok=True)
M = np.array([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]]); WP = np.array([.95047, 1., 1.08883])
def lab(rgb):
    c = rgb / 255.; c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92) @ M.T / WP; f = np.where(c > .008856, np.cbrt(c), 7.787 * c + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def rgb(L):
    y = (L[..., 0] + 16) / 116; f = np.stack([L[..., 1] / 500 + y, y, y - L[..., 2] / 200], -1); f = np.maximum(f, 0); c = np.where(f > .2068966, f ** 3, (f - 16 / 116) / 7.787) * WP @ np.linalg.inv(M).T; c = np.clip(c, 0, None); return (np.clip(np.where(c > .0031308, 1.055 * c ** (1 / 2.4) - .055, 12.92 * c), 0, 1) * 255).round().astype("uint8")
def seq(spec, norm):
    L = []
    for i, o, s, d in spec: L += [nn.Conv2d(i, o, 3, s, d, d), nn.ReLU(True)]
    return nn.Sequential(*L, *([nn.BatchNorm2d(spec[-1][1])] if norm else []))
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.model1 = seq([(1, 64, 1, 1), (64, 64, 2, 1)], 1); s.model2 = seq([(64, 128, 1, 1), (128, 128, 2, 1)], 1); s.model3 = seq([(128, 256, 1, 1), (256, 256, 1, 1), (256, 256, 2, 1)], 1); s.model4 = seq([(256, 512, 1, 1)] + [(512, 512, 1, 1)] * 2, 1)
        s.model5 = seq([(512, 512, 1, 2)] * 3, 1); s.model6 = seq([(512, 512, 1, 2)] * 3, 1); s.model7 = seq([(512, 512, 1, 1)] * 3, 1)
        s.model8 = nn.Sequential(nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.ReLU(True), *seq([(256, 256, 1, 1)] * 2, 0), nn.Conv2d(256, 313, 1)); s.model_out = nn.Conv2d(313, 2, 1, bias=False)
    def forward(s, L):
        x = (L - 50) / 100
        for k in range(1, 9): x = getattr(s, "model%d" % k)(x)
        return x
net = Net().eval(); print(net.load_state_dict(torch.load(WT, map_location="cpu", weights_only=True))); Q = net.model_out.weight.detach()[:, :, 0, 0].T.numpy() * 110; print("colours it can choose from", Q.shape)
chroma = lambda ab: np.hypot(ab[..., 0], ab[..., 1]); rows = []
for p in sorted(glob.glob(D + "/*.jpg") + glob.glob(D + "/*.png")):
    im = Image.open(p).convert("RGB"); im.thumbnail((640, 640)); W, H = im.size; T = lab(np.asarray(im, float)); sm = lab(np.asarray(im.resize((256, 256), Image.BICUBIC), float))
    with torch.no_grad(): P = net(torch.tensor(sm[None, None, ..., 0]).float()).softmax(1)[0].numpy()
    A = {"average": np.tensordot(P, Q, (0, 0)), "favourite": Q[P.argmax(0)]}; r = dict(name=os.path.basename(p)[:-4], size=[W, H]); t = T[..., 1:]; r["true"] = float(chroma(t).mean())
    for k, a in A.items():
        up = np.stack([np.asarray(Image.fromarray(a[..., i].astype("float32")).resize((W, H), Image.BILINEAR)) for i in (0, 1)], -1); r[k] = float(chroma(up).mean()); r["err_" + k] = float(np.hypot(*(np.moveaxis(up - t, -1, 0))).mean()); h = up.mean((0, 1)); r["mean_" + k] = [round(float(v), 1) for v in h]; Image.fromarray(rgb(np.dstack([T[..., 0], up]))).save(f"{OUT}/{r['name']}_{k}.png")
    r["err_grey"] = r["true"]; r["mean_true"] = [round(float(v), 1) for v in t.mean((0, 1))]; im.save(f"{OUT}/{r['name']}_true.png"); Image.fromarray(rgb(np.dstack([T[..., :1], 0 * t]))).save(f"{OUT}/{r['name']}_grey.png"); np.savez_compressed(f"{OUT}/{r['name']}.npz", P=P.astype("float16")); rows.append(r)
    print("%-22s colour strength: true %4.1f average %4.1f favourite %4.1f | distance from truth: average %4.1f favourite %4.1f left grey %4.1f" % (r["name"][:22], r["true"], r["average"], r["favourite"], r["err_average"], r["err_favourite"], r["err_grey"]))
np.save(OUT + "/colours.npy", Q); m = lambda k: np.mean([r[k] for r in rows]); print(len(rows), "photos | strength true %.1f average %.1f favourite %.1f | distance average %.1f favourite %.1f grey %.1f" % tuple(m(k) for k in ("true", "average", "favourite", "err_average", "err_favourite", "err_grey"))); print("average closer to the truth than the favourite in", sum(r["err_average"] < r["err_favourite"] for r in rows)); json.dump(rows, open(OUT + "/results.json", "w"), indent=1)
