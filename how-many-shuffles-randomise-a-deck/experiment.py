"""How many riffle shuffles randomise a 52-card deck?
Exact: Bayer & Diaconis (1992). Under the Gilbert-Shannon-Reeds riffle model, after k
shuffles a permutation with r rising sequences has probability C(2^k + n - r, n) / 2^(kn).
The number of permutations with r rising sequences is the Eulerian number A(n, r-1).
Total variation distance to uniform = 1/2 * sum_r A(n,r-1) * |P_r - 1/n!|.
Simulation: GSR riffles in numpy, plus a game-level test (where the old top card ends up)."""
import json, math
from fractions import Fraction
import numpy as np

n = 52
# Eulerian numbers A(n, m): permutations of n with m descents (m+1 rising sequences)
A = [[0]*(n+1) for _ in range(n+1)]; A[0][0] = 1
for i in range(1, n+1):
    for m in range(i):
        A[i][m] = (m+1)*A[i-1][m] + ((i-m)*A[i-1][m-1] if m else 0)
assert sum(A[n]) == math.factorial(n)
U = Fraction(1, math.factorial(n))
tv = {}
for k in range(1, 13):
    a = 2**k
    d = Fraction(0)
    for r in range(1, n+1):
        P = Fraction(math.comb(a + n - r, n), a**n)
        d += A[n][r-1] * abs(P - U)
    tv[k] = float(d/2)
print("total variation distance after k riffles:")
for k, v in tv.items(): print(f"  {k:2d}: {v:.3f}")

# Simulation of GSR riffles
rng = np.random.default_rng(2026)
def riffle(deck):
    c = rng.binomial(n, 0.5)
    L, R = list(deck[:c]), list(deck[c:])
    out = []
    while L or R:
        if rng.random() < len(L)/(len(L)+len(R)): out.append(L.pop(0))
        else: out.append(R.pop(0))
    return out
def rising(perm):  # rising sequences: count of i where card i+1 comes before card i
    pos = np.empty(n, int); pos[np.array(perm)] = np.arange(n)
    return 1 + int(np.sum(pos[1:] < pos[:-1]))
T = 20000
sim = {}
for k in (1, 3, 5, 7, 10):
    top_in_top = 0; rs = []
    for _ in range(T):
        d = list(range(n))
        for _ in range(k): d = riffle(d)
        rs.append(rising(d))
        top_in_top += d.index(0) < 13      # original top card still in the top quarter
    sim[k] = dict(mean_rising=float(np.mean(rs)), top_card_in_top_quarter=top_in_top/T)
    print(k, sim[k])
# a truly random deck: mean rising sequences = (n+1)/2 = 26.5, top quarter 13/52 = 25%
fact52 = math.factorial(52)
json.dump(dict(tv=tv, sim=sim, n=n, factorial_52=str(fact52), digits=len(str(fact52)),
               uniform_mean_rising=(n+1)/2), open("results.json", "w"), indent=1)
