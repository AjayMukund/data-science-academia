"""Sherlock cracked the Dancing Men code. Could a computer? Frequency analysis on a substitution cipher.
Learns letter statistics from seven Sherlock Holmes books (Project Gutenberg) and attacks text from the eighth,
The Return of Sherlock Holmes (which holds "The Adventure of the Dancing Men"), including the story's own messages.
Plain Python + numpy. The books are downloaded from the official mirror on first run."""
import os, re, json, math, time, random, string, collections, urllib.request
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
TRAIN = [244, 2097, 1661, 834, 3289, 2350, 2852]; TEST = 108
A = string.ascii_uppercase

def text(n):
    p = os.path.join(DL, "%d.txt" % n)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        for i, url in enumerate(["https://gutenberg.pglaf.org/cache/epub/%d/pg%d.txt" % (n, n),
                                 "https://aleph.pglaf.org/cache/epub/%d/pg%d.txt" % (n, n)] * 3):
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=120).read()
                open(p, "wb").write(data); break
            except Exception as e:
                print("retry", n, e); time.sleep(10 * (i + 1))
    t = open(p, encoding="utf-8-sig", errors="replace").read()
    a = re.search(r"\*\*\* ?START OF.*?\*\*\*", t); b = re.search(r"\*\*\* ?END OF", t)
    return t[a.end():b.start()]

letters = lambda t: re.sub(r"[^A-Z]", "", t.upper())
train = "".join(letters(text(n)) for n in TRAIN)
C = collections.Counter(train); N = len(train)
FREQ = [(c, round(100 * C[c] / N, 2)) for c, _ in C.most_common()]
ORDER = "".join(c for c, _ in FREQ)
Q = collections.Counter(train[i:i + 4] for i in range(len(train) - 3)); QN = sum(Q.values())
QLOG = {q: math.log10(v / QN) for q, v in Q.items()}; FLOOR = math.log10(0.01 / QN)
score = lambda s: sum(QLOG.get(s[i:i + 4], FLOOR) for i in range(len(s) - 3))

def encrypt(p, rng):
    k = list(A); rng.shuffle(k); key = dict(zip(A, k))
    return "".join(key[c] for c in p)

def freq_crack(c):
    """Holmes's first step only: the commonest symbol is E, the next T, and so on."""
    rank = [x for x, _ in collections.Counter(c).most_common()]
    m = {x: ORDER[i] for i, x in enumerate(rank)}
    return "".join(m[x] for x in c)

def climb(c, rng, restarts=30, iters=4000):
    """Frequency start, then swap pairs of letters while the text reads more like English (4-letter chunks)."""
    best_s, best_p = -1e9, None
    rank = [x for x, _ in collections.Counter(c).most_common()]
    rank += [x for x in A if x not in rank]
    for r in range(restarts):
        key = {x: ORDER[i] for i, x in enumerate(rank)}
        if r:
            vals = list(key.values()); rng.shuffle(vals); key = dict(zip(key, vals))
        p = "".join(key[x] for x in c); s = score(p); stale = 0
        for _ in range(iters):
            a, b = rng.sample(A, 2)
            k2 = dict(key); k2[a], k2[b] = key[b], key[a]
            p2 = "".join(k2[x] for x in c); s2 = score(p2)
            if s2 > s:
                key, p, s, stale = k2, p2, s2, 0
            else:
                stale += 1
                if stale > 1500: break
        if s > best_s: best_s, best_p = s, p
    return best_p

acc = lambda a, b: sum(x == y for x, y in zip(a, b)) / len(a)

R = {"train_letters": N, "freq_top": FREQ[:12], "e_one_in": round(N / C["E"], 1)}
# the story's own messages, in the order the reader meets them (Holmes cracks them with "ELSIE ... PREPARE" last)
MSG = ["AM HERE ABE SLANEY", "AT ELRIGES", "COME ELSIE", "NEVER", "ELSIE PREPARE TO MEET THY GOD"]
story = letters(" ".join(MSG))
rng = random.Random(1898)
R["story_letters"] = len(story)
cs = encrypt(story, rng)
fc = freq_crack(cs); hc = climb(cs, rng)
R["story_freq_only"] = dict(guess=fc, right=round(100 * acc(fc, story)))
R["story_climb"] = dict(guess=hc, right=round(100 * acc(hc, story)))
cE = collections.Counter(story).most_common(3); R["story_top3"] = cE

# random passages from the held-out book, by length
body = letters(text(TEST)); R["by_length"] = {}
for L in (60, 100, 150, 200, 400):
    f, h, solved = [], [], 0
    for t in range(40):
        i = rng.randrange(len(body) - L); p = body[i:i + L]; c = encrypt(p, rng)
        f.append(acc(freq_crack(c), p)); a = acc(climb(c, rng, restarts=12), p); h.append(a); solved += a >= 0.95
    R["by_length"][L] = dict(freq_only=round(100 * sum(f) / len(f)), climb=round(100 * sum(h) / len(h)), climb_solved_pct=round(100 * solved / 40))
    print(L, R["by_length"][L], flush=True)
json.dump(R, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
