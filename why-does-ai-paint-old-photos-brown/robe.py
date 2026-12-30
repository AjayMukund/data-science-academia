"""What did the AI think about the blue robe? Usage: python robe.py <out_dir from recolor.py> <photo name> [excluded names ...]
Every blue dot of the true photo (below the shoulders), and the 313 chances the network gave each patch there."""
import json, sys
import numpy as np
from PIL import Image
import importlib.util, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recolor.py"), encoding="utf-8").read(); i = src.index("M = np.array"); j = src.index("def seq("); exec("import numpy as np\n" + src[i:j])
D, N = sys.argv[1:3]; Q = np.load(D + "/colours.npy"); P = np.load(f"{D}/{N}.npz")["P"].astype(float); T = lab(np.asarray(Image.open(f"{D}/{N}_true.png").convert("RGB").resize((64, 64), Image.BOX), float))
hue = np.degrees(np.arctan2(T[..., 2], T[..., 1])) % 360; ch = np.hypot(T[..., 1], T[..., 2]); y = np.arange(64)[:, None] / 64; mask = (ch > 25) & (hue > 230) & (hue < 320) & (y > .3); print("blue patches", mask.sum(), "true colour", T[mask].mean(0).round(1))
p = P[:, mask]; p = p / p.sum(0); m = p.mean(1); c = np.hypot(*Q.T); h = np.degrees(np.arctan2(Q[:, 1], Q[:, 0])) % 360
fam = {"near grey": c < 15, "blue and purple": (c >= 15) & (h >= 230) & (h < 330), "green": (c >= 15) & (h >= 110) & (h < 230), "yellow": (c >= 15) & (h >= 75) & (h < 110), "red and orange": (c >= 15) & ((h < 75) | (h >= 330))}; assert sum(v.sum() for v in fam.values()) == 313
F = {k: float(m[v].sum()) for k, v in fam.items()}; print("chances over the robe", {k: round(100 * v, 1) for k, v in F.items()}); L = float(T[mask][:, 0].mean()); av = m @ Q
def hexof(ab, l=None): return "#%02x%02x%02x" % tuple(int(v) for v in rgb(np.array([[[l or max(L, 45), *ab]]], float))[0, 0])
cent = {k: hexof(m[v] @ Q[v] / m[v].sum(), 50) for k, v in fam.items()}; print("average of all of them", av.round(1), hexof(av, 50), "| family colours", cent); o = np.argsort(-m)[:8]; print("top single colours", [(hexof(Q[k], 50), round(100 * m[k], 1)) for k in o])
fav = Q[p.argmax(0)]; best = p.max(0); print("favourite: mean chance %.3f" % best.mean(), "blue or purple in %.3f of patches" % np.mean([(fam["blue and purple"])[k] for k in p.argmax(0)]), "red/orange %.3f grey %.3f" % (np.mean(fam["red and orange"][p.argmax(0)]), np.mean(fam["near grey"][p.argmax(0)])))
R = [r for r in json.load(open(D + "/results.json")) if r["name"] not in sys.argv[3:]]; g = lambda k: float(np.mean([r[k] for r in R])); print(len(R), "photos:", {k: round(g(k), 1) for k in ("true", "average", "favourite", "err_average", "err_favourite", "err_grey")}, "average closer than favourite in", sum(r["err_average"] < r["err_favourite"] for r in R), "| average paler than the truth in", sum(r["average"] < r["true"] for r in R))
V = []        # only the strongly coloured dots, by true hue
for r in R:
    t = lab(np.asarray(Image.open(f"{D}/{r['name']}_true.png").convert("RGB"), float))[::3, ::3, 1:].reshape(-1, 2); a = lab(np.asarray(Image.open(f"{D}/{r['name']}_average.png").convert("RGB"), float))[::3, ::3, 1:].reshape(-1, 2); V.append(np.hstack([t, a]))
V = np.vstack(V); tc = np.hypot(V[:, 0], V[:, 1]); th = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360; ac = np.hypot(V[:, 2], V[:, 3]); print("strength kept by the average, dots with true strength over 35, by hue:")
for k, (a, b) in {"blue/purple": (230, 330), "green": (110, 230), "yellow": (75, 110), "red/orange": (330, 435)}.items(): s = (tc > 35) & (((th >= a) & (th < b)) | ((th + 360 >= a) & (th + 360 < b))); print("  %-12s dots %6d true %.0f average %.0f, mean colour %s" % (k, s.sum(), tc[s].mean(), ac[s].mean(), hexof(V[s, 2:].mean(0), 50)))
json.dump(dict(families=F, family_colours=cent, average=hexof(av, 50), true=hexof(T[mask][:, 1:].mean(0), 50), patches=int(mask.sum()), photos=len(R), **{k: g(k) for k in ("true", "average", "favourite", "err_average", "err_favourite")} if False else dict(strength_true=g("true"), strength_average=g("average"), strength_favourite=g("favourite"), err_average=g("err_average"), err_favourite=g("err_favourite"), avg_closer=sum(r["err_average"] < r["err_favourite"] for r in R), avg_paler=sum(r["average"] < r["true"] for r in R))), open(D + "/robe.json", "w"), indent=1)
