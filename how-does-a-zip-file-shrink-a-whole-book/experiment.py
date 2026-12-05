"""How does a zip file shrink a whole book? (Huffman coding, entropy, and what zip adds)
Data: Moby-Dick, Project Gutenberg eBook #2701 (public domain in the US); the Gutenberg header and licence are cut off.
We measure: 8 bits per character (plain text), a Huffman code built from the book's own letter counts, the entropy
limit for coding letters one at a time, and what real compressors do (zip/DEFLATE, bz2, xz from Python's standard
library). Needs: nothing outside the standard library. Downloads ~1.3 MB on first run."""
import os, json, heapq, math, zlib, bz2, lzma, collections, urllib.request
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
URL = "https://www.gutenberg.org/cache/epub/2701/pg2701.txt"
P = os.path.join(DL, "pg2701.txt")
if not os.path.exists(P) or os.path.getsize(P) == 0:
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-script"}), timeout=120).read())
raw = open(P, encoding="utf-8-sig").read().replace("\r\n", "\n")
a = raw.index("*** START OF THE PROJECT GUTENBERG EBOOK"); a = raw.index("\n", a) + 1
b = raw.index("*** END OF THE PROJECT GUTENBERG EBOOK")
text = raw[a:b].strip()
data = text.encode("utf-8")
cnt = collections.Counter(text)
N = len(text)
# Huffman code lengths (ties broken by symbol so the code is reproducible)
heap = [(c, i, ch) for i, (ch, c) in enumerate(sorted(cnt.items()))]
heapq.heapify(heap); parent = {}; k = len(heap)
nodes = {}
while len(heap) > 1:
    c1, i1, n1 = heapq.heappop(heap); c2, i2, n2 = heapq.heappop(heap)
    nid = ("node", k); k += 1
    parent[(i1, n1)] = (nid,); parent[(i2, n2)] = (nid,)
    nodes[nid] = ((i1, n1), (i2, n2))
    heapq.heappush(heap, (c1 + c2, k, nid))
# walk down from the root to give each symbol its code
root = heap[0]; codes = {}
def walk(node, pre):
    key = node[2] if len(node) == 3 else node
    if isinstance(key, tuple) and key and key[0] == "node":
        l, r = nodes[key]
        walk((None, l[0], l[1]) if not (isinstance(l[1], tuple) and l[1][0] == "node") else l[1], pre + "0")
        walk((None, r[0], r[1]) if not (isinstance(r[1], tuple) and r[1][0] == "node") else r[1], pre + "1")
    else:
        codes[key] = pre or "0"
walk(root, "")
huff_bits = sum(cnt[ch] * len(codes[ch]) for ch in cnt)
# check the code: every symbol coded, prefix-free (Kraft sum exactly 1), and the whole book round-trips
assert set(codes) == set(cnt)
assert abs(sum(2.0 ** -len(c) for c in codes.values()) - 1) < 1e-12
cs = sorted(codes.values()); assert all(not cs[i + 1].startswith(cs[i]) for i in range(len(cs) - 1))
bits = "".join(codes[ch] for ch in text); assert len(bits) == huff_bits
dec, cur, inv = [], "", {v: k for k, v in codes.items()}
for bt in bits:
    cur += bt
    if cur in inv: dec.append(inv[cur]); cur = ""
assert "".join(dec) == text and cur == ""
H = -sum(c / N * math.log2(c / N) for c in cnt.values())
R = {"characters": N, "utf8_bytes": len(data), "distinct_symbols": len(cnt), "words": len(text.split()),
     "bits_plain": 8, "bits_fixed_min": math.ceil(math.log2(len(cnt))),
     "bits_huffman": round(huff_bits / N, 3), "bits_entropy": round(H, 3),
     "size_plain_kb": round(len(data) / 1024), "size_huffman_kb": round(huff_bits / 8 / 1024)}
for name, f in (("zip", lambda d: zlib.compress(d, 9)), ("bz2", lambda d: bz2.compress(d, 9)), ("xz", lambda d: lzma.compress(d, preset=9))):
    z = f(data); R["bits_" + name] = round(len(z) * 8 / N, 3); R["size_%s_kb" % name] = round(len(z) / 1024)
top = cnt.most_common()
show = lambda ch: {" ": "space", "\n": "newline"}.get(ch, ch)
R["commonest"] = [(show(ch), c, round(100 * c / N, 2), codes[ch]) for ch, c in top[:8]]
R["rarest_letters"] = [(ch, cnt[ch], codes[ch]) for ch in sorted((c for c in cnt if c.isalpha() and c.isascii()), key=lambda c: cnt[c])[:6]]
R["code"] = {show(ch): codes[ch] for ch in "etaoinsrhzqxjk "}
R["counts"] = {show(ch): cnt[ch] for ch in "etaoinsrhzqxjk "}
words = collections.Counter(w.strip('.,;:!?"\'()-').lower() for w in text.split())
R["top_words"] = words.most_common(10); R["whale"] = words["whale"]
R["the_whale_phrase"] = text.lower().count("the whale")
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in R.items() if k not in ("code", "counts")}, indent=1, ensure_ascii=False)[:2500]); print(R["code"]); print(R["counts"])
# the catch: compress the compressed file again; and a file of random bytes the same size
z1 = zlib.compress(data, 9); z2 = zlib.compress(z1, 9)
rnd = __import__("random").Random(1).randbytes(len(data))
R["zip_twice_bytes"] = [len(z1), len(z2)]; R["zip_twice_grew"] = len(z2) > len(z1)
R["random_bytes_zip"] = [len(rnd), len(zlib.compress(rnd, 9))]
R["zip_saving_pct"] = round(100 * (1 - len(z1) / len(data)), 1)
R["huffman_saving_pct"] = round(100 * (1 - huff_bits / 8 / len(data)), 1)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(R["zip_twice_bytes"], R["random_bytes_zip"], R["zip_saving_pct"], R["huffman_saving_pct"])
# code length (tree depth) for the space and every English letter, for the picture of rare letters sinking
dep = collections.defaultdict(list)
for ch in sorted((c for c in cnt if (c.isascii() and c.isalpha()) or c == " "), key=lambda c: -cnt[c]):
    dep[len(codes[ch])].append(show(ch))
R["depths"] = {str(k): dep[k] for k in sorted(dep)}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(R["depths"])
