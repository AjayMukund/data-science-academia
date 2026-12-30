"""Which language is this message in? Only counts of three-letter chunks.
Usage: python which_language.py <folder with eng.bz2, fra.bz2 ... from downloads.tatoeba.org> [out.json]"""
import bz2, collections, glob, json, math, os, random, re, sys

random.seed(0)
TRAIN, TEST = 10000, 300
clean = lambda s: " " + " ".join(re.sub(r"[\W\d_]+", " ", s.lower()).split()) + " "
chunks = lambda s: [s[i:i + 3] for i in range(len(s) - 2)]
train, test = {}, {}
for path in sorted(glob.glob(sys.argv[1] + "/*.bz2")):
    lang, seen = os.path.basename(path)[:3], set()
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k >= 60000: break
            seen.add(clean(line.rstrip("\n").split("\t")[2]))
    seen = sorted(s for s in seen if len(s) > 4); random.shuffle(seen)
    test[lang], train[lang] = seen[:3000], seen[3000:3000 + TRAIN]
count = {k: collections.Counter(c for s in v for c in chunks(s)) for k, v in train.items()}
every = set().union(*count.values()); total = {k: sum(c.values()) for k, c in count.items()}
print(len(train), "languages, sentences to learn from:", {k: len(v) for k, v in train.items()}, "| different chunks", len(every))
def scores(text, langs=None):
    return sorted(((sum(math.log((count[k][c] + .1) / (total[k] + .1 * len(every))) for c in chunks(clean(text))), k) for k in langs or count), reverse=True)
def chance(text):
    s = scores(text); z = [math.exp(a - s[0][0]) for a, _ in s]; return [(k, round(a / sum(z), 3)) for a, (_, k) in zip(z, s)][:3]
result = {}; mixed = collections.Counter()
for n in (1, 2, 3, 5, 8):
    ok = tot = 0; per = collections.Counter()
    for k, v in test.items():
        pool = [s.split() for s in v if len(s.split()) >= n][:TEST]
        for w in pool:                       # the first n words, as they are typed
            g = scores(" ".join(w[:n]))[0][1]; ok += g == k; tot += 1; per[k] += g == k
            if n == 3 and g != k: mixed[tuple(sorted((k, g)))] += 1
    result[n] = [ok, tot]; print("first %d words: right %d of %d = %.1f%% | worst %s" % (n, ok, tot, 100 * ok / tot, per.most_common()[-3:]))
print("mixed up most, 3 words:", mixed.most_common(5), "of", sum(mixed.values()))
E = ["jeg elsker deg", "jeg elsker dig", "deg", "dig", "jeg", "jeg elsker", "i love you", "ich liebe dich", "je t'aime", "te amo", "see you at the station", "chat", "pain", "gift", "hello", "ok", "lol", "haha", "la casa", "see you tomorrow mi amor"]
ex = {t: chance(t) for t in E}
for t, c in ex.items(): print("%-26s %s" % (t, c))
for c in (" de", "deg", "eg ", "dig", "ig ", "the", "he ", "sch", "ker"): print(repr(c), "per 10,000 chunks:", {k: round(1e4 * count[k][c] / total[k], 1) for k in ("nob", "dan", "swe", "eng", "deu", "fra")})
print("top chunks:", {k: [c for c, _ in count[k].most_common(8)] for k in ("eng", "fra", "deu", "nob", "dan", "spa")})
json.dump(dict(chunks={c: {k: 1e4 * count[k][c] / total[k] for k in ("nob", "dan", "eng", "deu")} for c in ("the", "sch", "deg", "dig")}, result=result, mixed=[[*k, v] for k, v in mixed.most_common(8)], mixed_total=sum(mixed.values()), examples=ex), open(sys.argv[2] if len(sys.argv) > 2 else "language.json", "w"), indent=1)
