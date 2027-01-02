"""Three tills, one queue each, against one shared line. Same shoppers, same service times."""
import numpy as np, heapq, sys
rng = np.random.default_rng(1)
N, K = 400_000, 3
for rho in (.75, .85, .92):
    arr = np.cumsum(rng.exponential(1 / (K * rho), N)) ; sv = rng.gamma(2, .5, N)      # mean 1 (call it two minutes), spread .7
    free, q = np.zeros(K), [[] for _ in range(K)]          # when each till clears everyone now in it; finish times of those in it
    wait, slower, eq_s, eq_n, start = np.zeros(N), 0, 0, 0, np.zeros(N); seen = 0
    for i in range(N):
        t = arr[i]
        for k in range(K):
            while q[k] and q[k][0] <= t: q[k].pop(0)
        L = [len(x) for x in q]; m = min(L); c = [k for k in range(K) if L[k] == m]; k = c[int(rng.integers(len(c)))]
        w = np.maximum(free - t, 0); wait[i] = w[k]; start[i] = t + w[k]
        if m > 0:
            seen += 1; f = (np.delete(w, k) < w[k]).any(); slower += f
            if L[0] == L[1] == L[2]: eq_n += 1; eq_s += f
        free[k] = t + w[k] + sv[i]; q[k].append(free[k])
    h = [0.0] * K; w1 = np.zeros(N)
    for i in range(N):
        e = heapq.heappop(h); b = max(e, arr[i]); w1[i] = b - arr[i]; heapq.heappush(h, b + sv[i])
    later = np.minimum.accumulate(start[::-1])[::-1]; over = (np.append(later[1:], np.inf) < start - 1e-9)
    a, b = wait[5000:], w1[5000:]
    print(f'load {rho}: another till was faster, when you had to queue {slower/seen:.3f}; when all three looked equal {eq_s/eq_n:.3f} (n={eq_n})')
    print(f'  overtaken by a later arrival: separate {over[5000:].mean():.3f} (of those who waited {over[5000:][a>0].mean():.3f}), one line 0')
    for nm, x in (('separate', a), ('one line', b)): print(f'  {nm}: mean wait {2*x.mean():.2f} min, 1 in 20 over {2*np.quantile(x,.95):.1f}, 1 in 100 over {2*np.quantile(x,.99):.1f}, worst {2*x.max():.0f}')
# the pure sum: K equal queues, chance yours is the quickest = 1/K
for K_ in (3, 5, 10):
    x = rng.gamma(8, .5, (400_000, K_)); print(K_, 'equal queues of four: yours is quickest', round((x.argmin(1) == 0).mean(), 3))
