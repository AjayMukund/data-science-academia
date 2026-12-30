"""Best-choice problem: N flats in random order, yes or no on the spot. Look at r, then take the first that beats them all."""
import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); N, G = 20, 1_000_000
rng = np.random.default_rng(2027); A = np.argsort(rng.random((G, N), dtype=np.float32), 1).astype(np.int8)   # 0 = best
def exact(n, r): return 1 / n if r == 0 else r / n * sum(1 / (i - 1) for i in range(r + 1, n + 1))
r = dict(N=N, games=G, by_look={}); cm = np.minimum.accumulate(A, 1)
for L in range(N):
    if L == 0: got = A[:, 0]
    else:
        ok = A[:, L:] < cm[:, L - 1:L]; j = ok.argmax(1); got = np.where(ok.any(1), A[np.arange(G), L + j], A[:, -1])
    r['by_look'][L] = dict(best_pct=float((got == 0).mean() * 100), exact=float(exact(N, L) * 100), top3_pct=float((got < 3).mean() * 100), mean_rank=float(got.mean() + 1))
    if L == 7:
        none = ~ok.any(1); r['look7'] = dict(best_in_look_pct=float((A[:, :7] == 0).any(1).mean() * 100), left_with_last_pct=float(none.mean() * 100), second_or_worse=float((got > 0).mean() * 100), last_mean_rank=float(got[none].mean() + 1))
r['optimal'] = max(range(N), key=lambda L: exact(N, L)); r['hundred'] = {L: exact(100, L) * 100 for L in (36, 37, 38)}
json.dump(r, open(H + '/results.json', 'w'), indent=1); print(json.dumps(r, indent=1))
