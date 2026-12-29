"""How close is "terrific" to frightening words and to praising words, decade by decade? Also a check on eight words that should NOT move.
Usage: python terrific.py <coha-word_sgns.zip>"""
import io, json, pickle, sys, zipfile
import numpy as np
class Safe(pickle.Unpickler):
    def find_class(self, m, n): raise ValueError("unexpected object: %s.%s" % (m, n))
z = zipfile.ZipFile(sys.argv[1]); names = z.namelist()
BAD = "terrible frightful fearful dreadful appalling".split(); GOOD = "wonderful fantastic great marvelous fabulous".split()
CTRL = "water king bread tree river mother horse stone".split(); out = {}
for d in map(str, range(1830, 2010, 10)):
    W = np.load(io.BytesIO(z.read([n for n in names if n.endswith(d + "-w.npy")][0])), allow_pickle=False).astype(np.float32)
    V = Safe(io.BytesIO(z.read([n for n in names if n.endswith(d + "-vocab.pkl")][0])), encoding="latin-1").load()
    n = np.linalg.norm(W, axis=1); ok = n > 0; W[ok] /= n[ok, None]; ix = {w: i for i, w in enumerate(V) if ok[i]}
    m = lambda w, g: float(np.mean([W[ix[w]] @ W[ix[x]] for x in g if x in ix]))
    s = W @ W[ix["terrific"]]; s[~ok] = -1; top = [V[i] for i in np.argsort(-s)[1:13]]
    out[d] = dict(bad=m("terrific", BAD), good=m("terrific", GOOD), used_bad=[x for x in BAD if x in ix], used_good=[x for x in GOOD if x in ix], near=top)
    print(d, "scary %.2f good %.2f" % (out[d]["bad"], out[d]["good"]), len(W[0]), " ".join(top))
    if d in ("1830", "2000"): out["_" + d] = {w: [V[i] for i in np.argsort(-(W @ W[ix[w]]))[1:7]] for w in CTRL if w in ix}
for w in CTRL: print(w, "| 1830s:", " ".join(out["_1830"].get(w, [])), "| 2000s:", " ".join(out["_2000"].get(w, [])))
json.dump(out, open("terrific.json", "w"), indent=1)
