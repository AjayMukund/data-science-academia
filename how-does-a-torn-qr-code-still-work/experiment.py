"""Real QR codes, a stain of growing size dropped anywhere, read back by an ordinary decoder."""
import numpy as np, segno, zxingcpp, sys
rng = np.random.default_rng(3); TXT = 'Data Science Academia'
def grid(level): return np.array([[1 if c else 0 for c in r] for r in segno.make(TXT, error=level, boost_error=False, micro=False).matrix], np.uint8)
def read(g):
    im = np.kron(np.pad(1 - g, 4, constant_values=1), np.ones((6, 6), np.uint8)) * 255
    r = zxingcpp.read_barcodes(im.astype(np.uint8)); return bool(r) and r[0].text == TXT
for lv in 'LH':
    g = grid(lv); n = len(g); print(lv, 'squares', n, 'x', n, 'reads clean', read(g))
    yy, xx = np.mgrid[:n, :n]; fin = ((yy < 8) & (xx < 8)) | ((yy < 8) & (xx >= n - 8)) | ((yy >= n - 8) & (xx < 8))
    for share in (.03, .05, .08, .10, .12, .15, .20, .25):
        ok = tot = tries = 0; spots = set()
        while tot < 800 and tries < 60000:                       # a round stain that misses the three corner squares
            tries += 1; cy, cx = rng.uniform(0, n, 2); d = np.argsort(((yy + .5 - cy) ** 2 + (xx + .5 - cx) ** 2).ravel())[:round(share * n * n)]
            m = np.zeros(n * n, bool); m[d] = True; m = m.reshape(n, n)
            if (m & fin).any(): continue
            h = g.copy(); h[m] = rng.integers(0, 2) ; ok += read(h); tot += 1; spots.add(m.tobytes())
        print('  stain hides', share, 'reads', round(ok / max(tot, 1), 3), 'of', tot, 'different stains', len(spots))
g = grid('H'); n = len(g)
for nm, s in (('one corner square hidden', np.s_[:8, :8]), ('same size from the plain corner', np.s_[-8:, -8:])):
    h = g.copy(); h[s] = 0; print(nm, 'reads' if read(h) else 'fails')
q = segno.make(TXT, error='H', boost_error=False); print(q.designator, 'text letters', len(TXT))
for lv in 'LMQH': print(lv, segno.make(TXT, error=lv, boost_error=False, micro=False).designator)

for c, s in (('top left', np.s_[:8, :8]), ('top right', np.s_[:8, -8:]), ('bottom left', np.s_[-8:, :8]), ('bottom right', np.s_[-8:, -8:])):
    print(c, [bool(read(np.where(np.isin(np.arange(n * n).reshape(n, n), np.arange(n * n).reshape(n, n)[s]), v, g).astype(np.uint8))) for v in (0, 1)], 'share', round(64 / n / n, 3))
from segno import consts
print('3-H blocks', consts.ECC[3][consts.ERROR_LEVEL_H])
