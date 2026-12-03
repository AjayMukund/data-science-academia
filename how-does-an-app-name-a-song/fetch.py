"""
fetch.py - a few hundred songs from the Free Music Archive's "fma_small" set (Defferrard et al. 2017,
https://github.com/mdeff/fma): 8,000 30-second clips, each under its artist's Creative Commons licence.
The full zip is 7.7 GB; this reads only the files it needs out of it with HTTP range requests.

    python fetch.py --out <folder outside the project> [--n 300]
Writes <out>/audio/<id>.mp3 and <out>/tracks.json (id, artist, title, genre, licence).
"""
import argparse, csv, io, json, os, random, urllib.request, zipfile

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=300)
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
UA = {"User-Agent": "research-script"}


class Remote(io.RawIOBase):
    """A seekable read-only file over HTTP range requests (enough for zipfile)."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60)
        self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers=dict(UA, Range="bytes=%d-%d" % (self.pos, end)))
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(req, timeout=120).read(); break
            except Exception:
                if attempt == 3:
                    raise
        self.pos += len(data)
        return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


meta = zipfile.ZipFile(io.BufferedReader(Remote("https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"), 1 << 20))
raw = meta.read("fma_metadata/tracks.csv").decode("utf-8")
rows = list(csv.reader(io.StringIO(raw)))
h0, h1 = rows[0], rows[1]
col = {(h0[i], h1[i]): i for i in range(len(h0))}
info = {}
for r in rows[3:]:
    if len(r) < len(h0) or r[col[("set", "subset")]] != "small":
        continue
    info[int(r[0])] = dict(id=int(r[0]), artist=r[col[("artist", "name")]], title=r[col[("track", "title")]],
                           genre=r[col[("track", "genre_top")]], licence=r[col[("track", "license")]])
print(len(info), "tracks in fma_small")
z = zipfile.ZipFile(io.BufferedReader(Remote("https://os.unil.cloud.switch.ch/fma/fma_small.zip"), 1 << 20))
names = {int(os.path.basename(n)[:-4]): n for n in z.namelist() if n.endswith(".mp3")}
ids = sorted(set(names) & set(info)); random.seed(0); random.shuffle(ids)
got = []
for i in ids[:a.n]:
    p = os.path.join(a.out, "audio", "%06d.mp3" % i)
    if not os.path.exists(p):
        open(p, "wb").write(z.read(names[i]))
    got.append(info[i])
    if len(got) % 25 == 0:
        print(len(got), "fetched", flush=True)
json.dump(got, open(os.path.join(a.out, "tracks.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("done", len(got))
