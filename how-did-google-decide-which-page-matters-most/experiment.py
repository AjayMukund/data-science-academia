"""How did Google decide which page matters most? (PageRank on Wikipedia)
Data: Wikispeedia (West & Leskovec, SNAP, snap.stanford.edu/data/wikispeedia.html; CC BY-SA, from Wikipedia): 4,604
articles of a 2007 Wikipedia selection for schools, their links, and 51,318 games in which people clicked from one
article to a target. We rank pages two ways (count incoming links; PageRank, d = 0.85) and check both against where
real players actually went. Needs: numpy. Downloads ~10 MB on first run."""
import os, io, json, tarfile, urllib.request, urllib.parse, collections
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
URL = "https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz"
P = os.path.join(DL, os.path.basename(URL))
if not os.path.exists(P) or os.path.getsize(P) == 0:
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=300).read())
tf = tarfile.open(P)
def rows(name):
    m = [x for x in tf.getmembers() if x.name.endswith(name)][0]
    for ln in io.TextIOWrapper(tf.extractfile(m), "utf-8"):
        if ln.strip() and not ln.startswith("#"):
            yield ln.rstrip("\n").split("\t")
un = lambda s: urllib.parse.unquote(s).replace("_", " ")
arts = [un(r[0]) for r in rows("articles.tsv")]
ix = {a: i for i, a in enumerate(arts)}; N = len(arts)
edges = sorted(set((ix[un(a)], ix[un(b)]) for a, b in rows("links.tsv")))
out = collections.defaultdict(list)
for a, b in edges: out[a].append(b)
indeg = np.zeros(N); 
for a, b in edges: indeg[b] += 1
outdeg = np.array([len(out[i]) for i in range(N)])
# PageRank by power iteration; pages with no links out spread their score evenly
d = 0.85; pr = np.full(N, 1 / N)
for it in range(200):
    new = np.full(N, (1 - d) / N)
    dang = pr[outdeg == 0].sum()
    for a in range(N):
        if outdeg[a]:
            new[out[a]] += d * pr[a] / outdeg[a]
    new += d * dang / N
    if np.abs(new - pr).sum() < 1e-12: pr = new; break
    pr = new
R = {"articles": N, "links": len(edges), "pagerank_iterations": it + 1, "dead_ends": int((outdeg == 0).sum())}
rank_in = {i: r + 1 for r, i in enumerate(np.argsort(-indeg, kind="stable"))}
rank_pr = {i: r + 1 for r, i in enumerate(np.argsort(-pr, kind="stable"))}
R["top_by_links"] = [(arts[i], int(indeg[i]), rank_pr[i]) for i in np.argsort(-indeg, kind="stable")[:15]]
R["top_by_pagerank"] = [(arts[i], round(float(pr[i]) * 100, 3), int(indeg[i]), rank_in[i]) for i in np.argsort(-pr, kind="stable")[:15]]
# biggest climbers among the PageRank top 100: few links in, high PageRank
top100 = np.argsort(-pr, kind="stable")[:100]
R["climbers"] = sorted([(arts[i], rank_pr[i], rank_in[i], int(indeg[i])) for i in top100], key=lambda x: x[1] - x[2])[:10]
# who links to the biggest climber
c0 = ix[R["climbers"][0][0]]
R["climber_linked_from"] = sorted([(arts[a], rank_pr[a]) for a, b in edges if b == c0], key=lambda x: x[1])[:10]
# the random surfer, simulated: follow a random link 85% of the time, jump anywhere 15%
rng = np.random.default_rng(1); visits = np.zeros(N); cur = int(rng.integers(N)); STEPS = 1_000_000
for _ in range(STEPS):
    visits[cur] += 1
    if rng.random() < 0.15 or outdeg[cur] == 0: cur = int(rng.integers(N))
    else: cur = out[cur][int(rng.integers(outdeg[cur]))]
R["surfer_steps"] = STEPS
R["surfer_top"] = [(arts[i], round(float(visits[i]) / STEPS * 100, 3), round(float(pr[i]) * 100, 3)) for i in np.argsort(-visits, kind="stable")[:5]]
# real people: how often each page is passed through in finished games (excluding start and target)
thru = np.zeros(N); games = 0
for r in rows("paths_finished.tsv"):
    path = [p for p in r[3].split(";") if p != "<"]
    games += 1
    for p in path[1:-1]:
        if un(p) in ix: thru[ix[un(p)]] += 1
R["games"] = games; R["human_passes"] = int(thru.sum())
R["human_top"] = [(arts[i], int(thru[i]), rank_pr[i], rank_in[i]) for i in np.argsort(-thru, kind="stable")[:10]]
def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])
R["spearman_human_vs_pagerank"] = round(spearman(thru, pr), 3); R["spearman_human_vs_links"] = round(spearman(thru, indeg), 3)
R["spearman_pagerank_vs_links"] = round(spearman(pr, indeg), 3)
# top-10 overlap with what people used most
ht = set(np.argsort(-thru)[:10]); R["human_top10_in_pr_top10"] = len(ht & set(np.argsort(-pr)[:10])); R["human_top10_in_links_top10"] = len(ht & set(np.argsort(-indeg)[:10]))
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in R.items(): print(k, v)
# the hook pair: more links in, lower PageRank, because of WHO links
def linkers(name):
    t = ix[name]; ls = [a for a, b in edges if b == t]
    rk = sorted(rank_pr[a] for a in ls)
    return {"links_in": len(ls), "pagerank_rank": rank_pr[t], "links_rank": rank_in[t], "pagerank_pct": round(float(pr[t]) * 100, 4),
            "median_linker_rank": int(np.median(rk)), "linkers_in_top100": sum(1 for r in rk if r <= 100),
            "top_linkers": [arts[a] for a in sorted(ls, key=lambda a: rank_pr[a])[:6]],
            "example_linkers": [arts[a] for a in sorted(ls, key=lambda a: -rank_pr[a])[:6]],
            "linker_outlinks_median": int(np.median([outdeg[a] for a in ls]))}
R["pair"] = {"Judaism": linkers("Judaism"), "Binomial nomenclature": linkers("Binomial nomenclature")}
R["earth"] = {"human_passes": int(thru[ix["Earth"]]), "human_rank": int(np.argsort(np.argsort(-thru, kind="stable"))[ix["Earth"]]) + 1, "pagerank_rank": rank_pr[ix["Earth"]]}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(R["pair"], indent=1)); print(R["earth"])
