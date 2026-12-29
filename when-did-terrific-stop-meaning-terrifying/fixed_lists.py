"""Does the crossover survive when only words present in EVERY decade are scored? Usage: python fixed_lists.py <coha-word_sgns.zip>"""
import io, pickle, sys, zipfile
import numpy as np
class Safe(pickle.Unpickler):
    def find_class(self, m, n): raise ValueError("unexpected object")
z = zipfile.ZipFile(sys.argv[1]); N = z.namelist()
BAD = "terrible frightful fearful dreadful appalling horrible awful hideous".split(); GOOD = "wonderful fantastic great marvelous fabulous excellent splendid delightful superb magnificent".split(); T = {}
for d in map(str, range(1830, 2010, 10)):
    W = np.load(io.BytesIO(z.read([n for n in N if n.endswith(d + "-w.npy")][0])), allow_pickle=False).astype(np.float32); V = Safe(io.BytesIO(z.read([n for n in N if n.endswith(d + "-vocab.pkl")][0])), encoding="latin-1").load()
    n = np.linalg.norm(W, axis=1); ix = {w: i for i, w in enumerate(V) if n[i] > 0}; t = W[ix["terrific"]] / n[ix["terrific"]]; T[d] = {w: float(t @ W[ix[w]] / n[ix[w]]) for w in BAD + GOOD if w in ix}
b, g = [[w for w in L if all(w in T[d] for d in T)] for L in (BAD, GOOD)]; print("in every decade:", b, g)
for d in T: print(d, "fixed %2.0f %2.0f" % (100 * np.mean([T[d][w] for w in b]), 100 * np.mean([T[d][w] for w in g])), {w: round(100 * v) for w, v in T[d].items()})
