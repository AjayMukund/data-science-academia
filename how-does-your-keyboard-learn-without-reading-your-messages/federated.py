"""How can a keyboard learn from many phones without collecting the messages? Only the lessons travel (federated averaging).
Usage: python federated.py <eng_sentences_detailed.tsv.bz2 from tatoeba.org> [out.json]. Each phone holds one writer's sentences."""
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
def suggest(m, a, b): k = m(torch.tensor([[ix.get(a, 1), ix.get(b, 1), 0]])).topk(6).indices[0].tolist(); return [V[i] for i in k if i > 1][:3]
R["suggest"] = {f"{a} {b}": suggest(net, a, b) for a, b in (("see", "you"), ("thank", "you"), ("how", "are"), ("i", "want"), ("going", "to"), ("i", "don't"), ("happy", "new"), ("on", "the"))}; print(R["suggest"])
# the catch: can we read a phone's words from its lesson? The word table only moves for words that were typed.
leak = []
for c in range(100):
    m = Next(); m.load_state_dict(net.state_dict()); g = net.e.weight.detach(); learn(m, TR[c], 1, .3); moved = set(torch.where((m.e.weight.detach() - g).abs().sum(1) > 0)[0].tolist()) - {0, 1}; typed = set(TR[c][:, :2].flatten().tolist()) - {0, 1}; leak.append((len(typed), len(moved), len(typed & moved)))
R["leak"] = dict(typed=float(np.mean([a for a, _, _ in leak])), found=float(np.mean([c for _, _, c in leak])), false=sum(b - c for _, b, c in leak)); print("words typed on a phone, read back from its lesson alone:", R["leak"])
for noise in ("sum of 20",):
    T = set(); [T.update(set(TR[c][:, :2].flatten().tolist())) for c in range(20)]; print("in the sum of 20 lessons only the union shows:", len(T) - 2, "words, with no name on them"); R["union20"] = len(T) - 2
R["seconds"] = round(time.time() - t0); json.dump(R, open(sys.argv[2] if len(sys.argv) > 2 else "federated.json", "w"), indent=1)
