"""Fair fight: Holmes saw flags marking word ends. Give the computer the word breaks too (quadgrams over letters + spaces)."""
import os, re, json, math, random, collections, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
ROOT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ex", os.path.join(ROOT, "experiment.py"))
src = open(os.path.join(ROOT, "experiment.py"), encoding="utf-8").read().split("R = {\"train_letters\"")[0]
ex = {"__file__": os.path.join(ROOT, "experiment.py")}; exec(compile(src, "experiment.py", "exec"), ex)
A, text, TRAIN, TEST = ex["A"], ex["text"], ex["TRAIN"], ex["TEST"]
words = lambda t: re.sub(r" +", " ", re.sub(r"[^A-Z]+", " ", t.upper())).strip()
train = " " + " ".join(words(text(n)) for n in TRAIN) + " "
Q = collections.Counter(train[i:i + 4] for i in range(len(train) - 3)); QN = sum(Q.values())
QLOG = {q: math.log10(v / QN) for q, v in Q.items()}; FLOOR = math.log10(0.01 / QN)
score = lambda s: sum(QLOG.get(s[i:i + 4], FLOOR) for i in range(len(s) - 3))
ORDER = ex["ORDER"]
def enc(p, rng):
    k = list(A); rng.shuffle(k); key = dict(zip(A, k)); key[" "] = " "; return "".join(key[c] for c in p)
def climb(c, rng, restarts=30, iters=4000):
    best_s, best_p = -1e9, None
    rank = [x for x, _ in collections.Counter(c.replace(" ", "")).most_common()]; rank += [x for x in A if x not in rank]
    for r in range(restarts):
        key = {x: ORDER[i] for i, x in enumerate(rank)}
        if r: v = list(key.values()); rng.shuffle(v); key = dict(zip(key, v))
        key[" "] = " "; p = " " + "".join(key[x] for x in c) + " "; s = score(p); stale = 0
        for _ in range(iters):
            a, b = rng.sample(A, 2); k2 = dict(key); k2[a], k2[b] = key[b], key[a]
            p2 = " " + "".join(k2[x] for x in c) + " "; s2 = score(p2)
            if s2 > s: key, p, s, stale = k2, p2, s2, 0
            else:
                stale += 1
                if stale > 1500: break
        if s > best_s: best_s, best_p = s, p.strip()
    return best_p
acc = lambda a, b: sum(x == y for x, y in zip(a, b) if y != " ") / sum(y != " " for y in b)
rng = random.Random(1898)
MSG = ["AM HERE ABE SLANEY", "AT ELRIGES", "COME ELSIE", "NEVER", "ELSIE PREPARE TO MEET THY GOD"]
R = {}
story = " ".join(MSG); g = climb(enc(story, rng), rng); R["story_spaces"] = dict(guess=g, right=round(100 * acc(g, story)))
print(R, flush=True)
body = words(text(TEST)); R["by_length_spaces"] = {}
for L in (60, 100, 150):
    h, solved = [], 0
    for t in range(40):
        i = rng.randrange(len(body) - L - 20); i = body.index(" ", i) + 1; p = body[i:]; n = 0; j = 0
        while n < L: n += p[j] != " "; j += 1
        p = p[:j].strip(); a = acc(climb(enc(p, rng), rng, restarts=12), p); h.append(a); solved += a >= 0.95
    R["by_length_spaces"][L] = dict(climb=round(100 * sum(h) / len(h)), solved_pct=round(100 * solved / 40)); print(L, R["by_length_spaces"][L], flush=True)
json.dump(R, open(os.path.join(ROOT, "results_spaces.json"), "w"), indent=1)
# for the screen: the commonest four-letter chunks inside words (no spaces) in the seven training books
inner = collections.Counter(q for q, v in Q.items() for _ in [0] if " " not in q)
R["top_chunks"] = [q for q, _ in sorted(((q, Q[q]) for q in inner), key=lambda t: -t[1])[:8]]
json.dump(R, open(os.path.join(ROOT, "results_spaces.json"), "w"), indent=1)
print(R["top_chunks"])
