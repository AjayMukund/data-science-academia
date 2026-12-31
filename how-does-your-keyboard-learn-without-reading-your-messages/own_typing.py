"""The fair test: is each phone better at its OWN owner's new sentences alone, with shared lessons, or with everything collected? (about 6 minutes)
Usage: python own_typing.py <eng_sentences_detailed.tsv.bz2 from tatoeba.org> [out.json]"""
import bz2, collections, json, re, sys, time
import numpy as np, torch
from torch import nn

torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0); t0 = time.time(); W = collections.defaultdict(list)
with bz2.open(sys.argv[1], "rt", encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) > 3 and p[3] not in ("\\N", ""): s = re.findall(r"[a-z']+", p[2].lower()); W[p[3]].append(s) if 3 <= len(s) <= 20 else None
us = sorted(k for k, v in W.items() if len(v) >= 240); rng.shuffle(us); us = us[:120]; S = [[W[u][i] for i in rng.choice(len(W[u]), 240, replace=False)] for u in us]
phones, new = S[:100], S[100:]; words = collections.Counter(w for v in phones for s in v for w in s); V = ["<start>", "<other>"] + [w for w, _ in words.most_common(3000)]; ix = {w: i for i, w in enumerate(V)}
def pairs(v): return torch.tensor([(a, b, c) for s in v for q in [[0, 0] + [ix.get(w, 1) for w in s]] for a, b, c in zip(q, q[1:], q[2:])])
TR = [pairs(v[:200]) for v in phones]; TE = pairs([s for v in new for s in v]); OWN = [pairs(v[200:]) for v in phones]
print(len(us), "writers with 240+ sentences used:", len(phones), "phones, 200 sentences each;", len(new), "other writers to test on,", len(TE), "words | vocabulary", len(V))
class Next(nn.Module):
    def __init__(s): super().__init__(); s.e = nn.Embedding(len(V), 48); s.h = nn.Linear(96, 96); s.o = nn.Linear(96, len(V))
    def forward(s, x): return s.o(torch.tanh(s.h(s.e(x[:, :2]).flatten(1))))
def top3(m, D):
    with torch.no_grad(): k = m(D).topk(4, 1).indices
    ok = n = 0; k = k.numpy(); y = D[:, 2].numpy()
    good = y > 1; hit = [(y[i] in [a for a in k[i] if a > 1][:3]) for i in range(len(y))]; return float(np.mean(hit)), int(good.sum())      # words outside the list count as misses
def learn(m, D, epochs, lr, bs=64, opt=None):
    opt = opt or torch.optim.SGD(m.parameters(), lr)
    for _ in range(epochs):
        for b in torch.randperm(len(D)).split(bs): l = nn.functional.cross_entropy(m(D[b]), D[b][:, 2]); opt.zero_grad(); l.backward(); opt.step()
R = {}; net = Next(); R["untrained"] = top3(net, TE)[0]; print("untrained: next word in its three suggestions %.3f" % R["untrained"])
alone = []
for k in range(8): torch.manual_seed(k); m = Next(); learn(m, TR[k], 12, 0, opt=torch.optim.Adam(m.parameters(), 2e-3)); alone.append(top3(m, TE)[0])
R["alone"] = float(np.mean(alone)); print("one phone alone, 200 sentences: %.3f (8 phones)" % R["alone"], round(time.time() - t0), "s", flush=True)
curve = []; start = {k: v.clone() for k, v in net.state_dict().items()}; mom = {k: torch.zeros_like(v) for k, v in start.items()}
for rd in range(1, 61):
    G = {k: v.clone() for k, v in net.state_dict().items()}; A = {k: torch.zeros_like(v) for k, v in G.items()}; pick = rng.choice(100, 20, replace=False)
    for c in pick:
        m = Next(); m.load_state_dict(G); learn(m, TR[c], 1, 1.0)
        for k, v in m.state_dict().items(): A[k] += (v - G[k]) / len(pick)         # the lesson: how the numbers moved
    mom = {k: .8 * mom[k] + A[k] for k in G}; net.load_state_dict({k: G[k] + mom[k] for k in G})
    if rd in (1, 2, 5, 10, 20, 30, 40, 50, 60): curve.append((rd, top3(net, TE)[0])); print("round", rd, "%.3f" % curve[-1][1], round(time.time() - t0), "s", flush=True)
R["federated"] = curve; torch.manual_seed(1); pool = Next(); allw = torch.cat(TR); best = 0
for ep in range(6): learn(pool, allw, 1, 0, 256, torch.optim.Adam(pool.parameters(), 2e-3 * .6 ** ep)); best = max(best, top3(pool, TE)[0])
R["pooled"] = best; print("all messages collected in one place: %.3f" % best)

O = dict(shared=[top3(net, d)[0] for d in OWN], pooled=[top3(pool, d)[0] for d in OWN], alone=[])
for k in range(100): torch.manual_seed(k); m = Next(); learn(m, TR[k], 12, 0, opt=torch.optim.Adam(m.parameters(), 2e-3)); O["alone"].append(top3(m, OWN[k])[0])
print("each phone on its owner's 40 new sentences, 100 phones:", {k: round(float(np.mean(v)), 3) for k, v in O.items()}, "| sharing beats learning alone on", sum(s > a for s, a in zip(O["shared"], O["alone"])), "phones")
json.dump(O, open(sys.argv[2] if len(sys.argv) > 2 else "own_typing.json", "w"))
