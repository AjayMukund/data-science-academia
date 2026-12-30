"""Friendship paradox on SNAP ego-Facebook (4,039 people, 88,234 friendships, anonymised)."""
import gzip, json, os, urllib.request
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
F = H + '/facebook_combined.txt.gz'
if not os.path.exists(F): urllib.request.urlretrieve('https://snap.stanford.edu/data/facebook_combined.txt.gz', F)   # 0.2 MB, Stanford SNAP
e = np.array([l.split() for l in gzip.open(H + '/facebook_combined.txt.gz', 'rt')], int)
n = e.max() + 1; nb = [[] for _ in range(n)]
for a, b in e: nb[a].append(b); nb[b].append(a)
d = np.array([len(x) for x in nb]); fm = np.array([d[x].mean() for x in nb]); fmed = np.array([np.median(d[x]) for x in nb])
rng = np.random.default_rng(2027); p = rng.integers(0, n, 1_000_000)
f = np.array([nb[i][int(u * d[i])] for i, u in zip(p, rng.random(len(p)))])
r = dict(people=int(n), friendships=len(e), min_deg=int(d.min()), mean=float(d.mean()), median=float(np.median(d)), max=int(d.max()),
  mean_of_friends_mean=float(fm.mean()), mean_friend_along_edges=float((d**2).sum() / d.sum()), pct_fewer_than_friends_average=float((d < fm).mean() * 100),
  pct_fewer_than_friends_median=float((d < fmed).mean() * 100), pct_equal=float((d == fm).mean() * 100),
  random_person=float(d[p].mean()), random_friend=float(d[f].mean()), friend_more_pct=float((d[f] > d[p]).mean() * 100), friend_fewer_pct=float((d[f] < d[p]).mean() * 100),
  top_degrees=np.sort(d)[::-1][:12].tolist(), top10pct_share_of_ends=float(np.sort(d)[::-1][:n // 10].sum() / d.sum() * 100), over_200=int((d > 200).sum()),
  no_top10=None)
# is it just the ten survey hubs? drop the ten biggest accounts and measure again
hub = set(np.argsort(d)[::-1][:10].tolist()); keep = np.array([a not in hub and b not in hub for a, b in e]); e2 = e[keep]
d2 = np.bincount(e2.ravel(), minlength=n); s = np.zeros(n); np.add.at(s, e2[:, 0], d2[e2[:, 1]]); np.add.at(s, e2[:, 1], d2[e2[:, 0]]); ok = d2 > 0
r['no_top10'] = dict(mean=float(d2[ok].mean()), friends=float((s[ok] / d2[ok]).mean()), pct_fewer=float((d2[ok] < s[ok] / d2[ok]).mean() * 100))
json.dump(r, open(H + '/results.json', 'w'), indent=1); print(json.dumps(r, indent=1))
