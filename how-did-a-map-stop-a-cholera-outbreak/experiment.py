"""How did a map stop a cholera outbreak? (John Snow, Soho, 1854)
Data: Snow's map as digitised by Waldo Tobler, from the HistData package (via the Rdatasets archive,
vincentarelbundock.github.io/Rdatasets): 578 deaths, 13 water pumps, the streets, and the daily counts.
For every death we find the nearest pump two ways: in a straight line, and walking along the streets (shortest path
over the street network). Then: how much of the street map is "closest to Broad Street", against how many of the
deaths are. Needs: numpy. Downloads four small CSVs on first run."""
import os, csv, json, heapq, collections, urllib.request
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
def get(name):
    p = os.path.join(DL, name + ".csv")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        url = "https://vincentarelbundock.github.io/Rdatasets/csv/HistData/%s.csv" % name
        open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60).read())
    return list(csv.DictReader(open(p, encoding="utf-8")))
deaths = np.array([[float(r["x"]), float(r["y"])] for r in get("Snow.deaths")])
P = get("Snow.pumps"); pumps = np.array([[float(r["x"]), float(r["y"])] for r in P]); names = [r["label"] for r in P]
BROAD = names.index("Broad St")
S = get("Snow.streets"); D = get("Snow.dates")
# street graph: consecutive points of each street are joined; identical points (to 1e-4) are one node
key = lambda x, y: (round(x, 4), round(y, 4))
nodes, adj = {}, collections.defaultdict(list)
def nid(x, y):
    k = key(x, y)
    if k not in nodes: nodes[k] = len(nodes)
    return nodes[k]
by_street = collections.defaultdict(list)
for r in S: by_street[r["street"]].append((float(r["x"]), float(r["y"])))
seglen = []
for pts in by_street.values():
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        a, b = nid(x1, y1), nid(x2, y2); w = float(np.hypot(x2 - x1, y2 - y1))
        if a != b: adj[a].append((b, w)); adj[b].append((a, w)); seglen.append((a, b, w))
xy = np.zeros((len(nodes), 2))
for (x, y), i in nodes.items(): xy[i] = (x, y)
snap = lambda p: int(np.argmin(np.hypot(*(xy - p).T)))
def dijkstra(src):
    dist = np.full(len(nodes), np.inf); dist[src] = 0; h = [(0.0, src)]
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]: continue
        for v, w in adj[u]:
            if d + w < dist[v]: dist[v] = d + w; heapq.heappush(h, (d + w, v))
    return dist
walk = np.array([dijkstra(snap(p)) for p in pumps])                    # pumps x nodes
dnode = [snap(d) for d in deaths]
off = [float(np.hypot(*(xy[n] - d))) for n, d in zip(dnode, deaths)]
near_walk = [int(np.argmin(walk[:, n])) for n in dnode]
near_line = [int(np.argmin(np.hypot(*(pumps - d).T))) for d in deaths]
R = {"deaths": len(deaths), "pumps": len(pumps), "street_nodes": len(nodes), "street_segments": len(seglen),
     "snap_offset_median": round(float(np.median(off)), 3), "snap_offset_max": round(float(max(off)), 3)}
cw, cl = collections.Counter(near_walk), collections.Counter(near_line)
R["nearest_by_walking"] = {names[k]: v for k, v in cw.most_common()}
R["nearest_in_straight_line"] = {names[k]: v for k, v in cl.most_common()}
R["broad_share_walking_pct"] = round(100 * cw[BROAD] / len(deaths), 1)
R["broad_share_line_pct"] = round(100 * cl[BROAD] / len(deaths), 1)
# street length closest (walking) to each pump: a segment belongs to the pump nearest its midpoint (both ends' mean)
own = collections.Counter()
for a, b, w in seglen:
    da, db = walk[:, a], walk[:, b]
    own[int(np.argmin((da + db) / 2))] += w
tot = sum(own.values())
R["street_share_pct"] = {names[k]: round(100 * v / tot, 1) for k, v in own.most_common()}
R["broad_street_share_pct"] = round(100 * own[BROAD] / tot, 1)
R["deaths_per_street_unit"] = {names[k]: round(cw[k] / own[k], 2) for k in own if own[k] > 0}
# deaths by walking distance from Broad Street, in rings of equal street length? simple: distance quartiles of street
db = np.array([walk[BROAD, n] for n in dnode])
R["death_walk_dist_median"] = round(float(np.median(db)), 2)
# the daily counts and the pump handle (removed 8 Sept 1854)
days = [(r["date"], int(r["attacks"]), int(r["deaths"])) for r in D if r["date"] and r["date"] != "NA"]
pk = max(days, key=lambda x: x[1])
hd = [d for d in days if d[0] == "1854-09-08"][0]
R["daily"] = days
R["peak_attacks"] = {"date": pk[0], "attacks": pk[1]}
R["handle_day"] = {"date": hd[0], "attacks": hd[1]}
R["attacks_before_handle"] = sum(a for d, a, _ in days if d < "1854-09-08"); R["attacks_from_handle"] = sum(a for d, a, _ in days if d >= "1854-09-08")
R["attacks_total_dated"] = sum(a for _, a, _ in days)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
for k, v in R.items():
    if k != "daily": print(k, v)
# Broad Street's streets vs everywhere else: deaths per unit of street length, and the ratio
inside = cw[BROAD] / own[BROAD]; outside = (len(deaths) - cw[BROAD]) / (tot - own[BROAD])
R["density_ratio_broad_vs_rest"] = round(inside / outside, 1)
R["three_day_attacks"] = sum(a for d, a, _ in days if d in ("1854-08-31", "1854-09-01", "1854-09-02"))
R["share_before_handle_pct"] = round(100 * R["attacks_before_handle"] / R["attacks_total_dated"], 1)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
print(R["density_ratio_broad_vs_rest"], R["three_day_attacks"], R["share_before_handle_pct"])
# the map for the video: street segments (with the pump each is nearest by walking), deaths (with theirs), pumps
segs_out = []
for a, b, w in seglen:
    da, db_ = walk[:, a], walk[:, b]
    segs_out.append([round(xy[a][0], 3), round(xy[a][1], 3), round(xy[b][0], 3), round(xy[b][1], 3), int(np.argmin((da + db_) / 2))])
MAP = {"streets": segs_out, "deaths": [[round(float(x), 3), round(float(y), 3), k] for (x, y), k in zip(deaths, near_walk)],
       "pumps": [[round(float(x), 3), round(float(y), 3), n] for (x, y), n in zip(pumps, names)], "broad": BROAD}
json.dump(MAP, open(os.path.join(ROOT, "map.json"), "w", encoding="utf-8"))
print(len(segs_out), len(MAP["deaths"]))
# an example for "not as the crow flies": a death whose straight-line pump differs from its walking pump (Broad St),
# with the walking route (shortest path) as coordinates
def path(src_node, dst_node):
    dist = np.full(len(nodes), np.inf); prev = {}; dist[src_node] = 0; h = [(0.0, src_node)]
    while h:
        d, u = heapq.heappop(h)
        if u == dst_node: break
        if d > dist[u]: continue
        for v, w in adj[u]:
            if d + w < dist[v]: dist[v] = d + w; prev[v] = u; heapq.heappush(h, (d + w, v))
    out = [dst_node]
    while out[-1] != src_node: out.append(prev[out[-1]])
    return out[::-1]
cands = [i for i in range(len(deaths)) if near_walk[i] == BROAD and near_line[i] != BROAD]
# the clearest example: where walking makes the straight-line pump furthest, relative to Broad Street
ex = max(cands, key=lambda i: walk[near_line[i], dnode[i]] - walk[BROAD, dnode[i]])
route = path(dnode[ex], snap(pumps[BROAD]))
MAP["example"] = {"death": [round(float(deaths[ex][0]), 3), round(float(deaths[ex][1]), 3)], "line_pump": near_line[ex], "walk_pump": BROAD,
                  "route": [[round(float(xy[n][0]), 3), round(float(xy[n][1]), 3)] for n in route],
                  "walk_to_broad": round(float(walk[BROAD, dnode[ex]]), 2), "walk_to_line_pump": round(float(walk[near_line[ex], dnode[ex]]), 2)}
R["example_differs"] = {"count": len(cands), "line_pump": names[near_line[ex]]}
json.dump(MAP, open(os.path.join(ROOT, "map.json"), "w", encoding="utf-8"))
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
print(R["example_differs"], MAP["example"]["walk_to_broad"], MAP["example"]["walk_to_line_pump"], len(MAP["example"]["route"]))
