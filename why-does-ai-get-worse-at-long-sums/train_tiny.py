"""Same tiny model, same sums, one change: write the answer backwards. Trained from scratch, measured.

A sum is written as text, one character per token: "48213+39071=087284". A small transformer (4 layers, width 128,
about 0.8M numbers) learns to continue it after "=". Two copies are trained identically (same seed, same sums, same
steps); the only difference is how the answer is written:
  forward  - "48213+39071=087284"   (left to right, as people write it)
  reversed - "48213+39071=482780"   (last digit first, the order the carries travel)
Every 250 steps both are tested on the same 1,000 unseen sums (exact match, greedy). After Lee et al., "Teaching
Arithmetic to Small Transformers" (ICLR 2024).

    pip install torch
    python train_tiny.py               # about 20-30 minutes on CPU

Writes out/tiny.json.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

V = "0123456789+="
STOI = {c: i for i, c in enumerate(V)}
D = 5                      # digits per operand
L = 2 * D + 2 + D + 1      # "aaaaa+bbbbb=" + 6 answer digits = 18


def sample(n, g):
    a = torch.randint(0, 10 ** D, (n,), generator=g)
    b = torch.randint(0, 10 ** D, (n,), generator=g)
    return a, b


def encode(a, b, rev):
    rows = []
    for x, y in zip(a.tolist(), b.tolist()):
        ans = "%06d" % (x + y)
        s = "%05d+%05d=" % (x, y) + (ans[::-1] if rev else ans)
        rows.append([STOI[c] for c in s])
    return torch.tensor(rows)


class Block(nn.Module):
    def __init__(s, w, h):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(w), nn.LayerNorm(w)
        s.att = nn.MultiheadAttention(w, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(s, x, mask):
        h = s.ln1(x)
        x = x + s.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))


class Tiny(nn.Module):
    def __init__(s, w=128, layers=4, heads=4):
        super().__init__()
        s.tok, s.pos = nn.Embedding(len(V), w), nn.Embedding(L, w)
        s.blocks = nn.ModuleList(Block(w, heads) for _ in range(layers))
        s.ln, s.out = nn.LayerNorm(w), nn.Linear(w, len(V))
        s.register_buffer("mask", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))

    def forward(s, idx):
        t = idx.shape[1]
        x = s.tok(idx) + s.pos(torch.arange(t))
        for b in s.blocks:
            x = b(x, s.mask[:t, :t])
        return s.out(s.ln(x))


@torch.no_grad()
def accuracy(m, a, b, rev):
    m.eval()
    seq = encode(a, b, rev)[:, :2 * D + 2]
    for _ in range(D + 1):
        nxt = m(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    want = encode(a, b, rev)[:, 2 * D + 2:]
    got = seq[:, 2 * D + 2:]
    m.train()
    return (got == want).all(1).float().mean().item(), got, want


def train(rev, a_test, b_test, steps, bs, seed):
    torch.manual_seed(seed)
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(seed + 1)          # the same training sums for both copies
    curve = []
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = 1e-3 * min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for p in opt.param_groups:
            p["lr"] = lr
        x = encode(*sample(bs, g), rev)
        logits = m(x[:, :-1])
        loss = F.cross_entropy(logits[:, 2 * D + 1:].reshape(-1, len(V)), x[:, 2 * D + 2:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0 or step == 1:
            acc = accuracy(m, a_test, b_test, rev)[0]
            curve.append({"step": step, "sums_seen": step * bs, "acc": acc, "loss": loss.item()})
            print("rev" if rev else "fwd", step, "loss %.3f acc %.3f  %.0fs" % (loss.item(), acc, time.time() - t0), flush=True)
    acc, got, want = accuracy(m, a_test, b_test, rev)
    wrong_digit = [0] * (D + 1)                        # which answer column is wrong (0 = leftmost)
    for gr, wr in zip(got.tolist(), want.tolist()):
        if rev:
            gr, wr = gr[::-1], wr[::-1]
        for j in range(D + 1):
            wrong_digit[j] += gr[j] != wr[j]
    return {"curve": curve, "final_acc": acc, "wrong_by_column": wrong_digit,
            "params": sum(p.numel() for p in m.parameters()), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads or os.cpu_count())
    os.makedirs("out", exist_ok=True)
    a_test, b_test = sample(1000, torch.Generator().manual_seed(999))
    res = {"digits": D, "steps": a.steps, "batch": a.bs}
    for rev in (False, True):
        res["reversed" if rev else "forward"] = train(rev, a_test, b_test, a.steps, a.bs, seed=0)
        json.dump(res, open("out/tiny.json", "w"), indent=1)
    print(json.dumps({k: (v["final_acc"], v["wrong_by_column"]) for k, v in res.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
