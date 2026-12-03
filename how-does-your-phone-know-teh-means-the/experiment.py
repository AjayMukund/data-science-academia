"""How does your phone know "teh" means "the"? Edit distance + word frequency (Norvig-style corrector).
Word counts: Peter Norvig's big.txt (~1.1M words of public-domain books). Real typos: Norvig's spell-testset1/2
(from the Birkbeck spelling error corpus, Roger Mitton). Plain Python, downloaded on first run."""
import os, re, sys, json, collections, urllib.request
# Ties (e.g. "wierd": weird 4, wired 4) are decided by Python's set order, which changes from run to run unless the
# hash seed is fixed - a genuine coin toss. Fix it so the run reproduces: with seed 1, "wierd" -> "wired".
if os.environ.get("PYTHONHASHSEED") != "1" and __name__ == "__main__":
    import subprocess; os.environ["PYTHONHASHSEED"] = "1"; sys.exit(subprocess.call([sys.executable] + sys.argv))
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
FILES = {"big.txt": "https://norvig.com/big.txt", "spell-testset1.txt": "https://norvig.com/spell-testset1.txt",
         "spell-testset2.txt": "https://norvig.com/spell-testset2.txt"}
def get(name):
    p = os.path.join(DL, name)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        data = urllib.request.urlopen(urllib.request.Request(FILES[name], headers={"User-Agent": "research-script"}), timeout=120).read()
        open(p, "wb").write(data)
    return open(p, encoding="utf-8", errors="replace").read()

WORDS = re.findall(r"[a-z]+", get("big.txt").lower()); C = collections.Counter(WORDS); TOTAL = len(WORDS)
AL = "abcdefghijklmnopqrstuvwxyz"
def edits1(w):
    s = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return set([a + b[1:] for a, b in s if b] + [a + b[1] + b[0] + b[2:] for a, b in s if len(b) > 1] +
               [a + c + b[1:] for a, b in s if b for c in AL] + [a + c + b for a, b in s for c in AL])
def edits2(w): return set(e2 for e1 in edits1(w) for e2 in edits1(e1))
known = lambda ws: set(w for w in ws if w in C)
def cands(w): return known([w]) or known(edits1(w)) or known(edits2(w)) or {w}
def fix_freq(w): return max(cands(w), key=lambda x: C[x])
def fix_alpha(w): return min(cands(w))                 # distance only: no idea which neighbour, take the first alphabetically
def dist(a, b):  # Damerau (optimal string alignment)
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] != b[j-1]))
            if i > 1 and j > 1 and a[i-1] == b[j-2] and a[i-2] == b[j-1]: d[i][j] = min(d[i][j], d[i-2][j-2] + 1)
    return d[-1][-1]

def tests(name):
    out = []
    for line in get(name).splitlines():
        if ":" not in line: continue
        right, wrongs = line.split(":"); out += [(right.strip(), w) for w in wrongs.split()]
    return out
T = tests("spell-testset1.txt") + tests("spell-testset2.txt")

R = {"corpus_words": TOTAL, "distinct_words": len(C), "typos": len(T)}
R["teh"] = dict(edit1_known=sorted(((w, C[w]) for w in known(edits1("teh"))), key=lambda x: (-x[1], x[0])),
                n_edits1=len(edits1("teh")), the_share=round(C["the"] / TOTAL * 100, 2))
dd = collections.Counter(min(dist(w, r), 3) for r, w in T)
R["distance_of_real_typos"] = {k: round(100 * v / len(T), 1) for k, v in sorted(dd.items())}
fr = sum(fix_freq(w) == r for r, w in T); al = sum(fix_alpha(w) == r for r, w in T)
R["fixed_pct"] = dict(distance_plus_frequency=round(100 * fr / len(T), 1), distance_only=round(100 * al / len(T), 1))
unk = [(r, w) for r, w in T if r not in C]
R["right_word_not_in_corpus_pct"] = round(100 * len(unk) / len(T), 1)
fails = [(w, fix_freq(w), r) for r, w in T if fix_freq(w) != r]
R["sample_fixes"] = [(w, fix_freq(w), r) for r, w in T if dist(w, r) == 1][:25]
R["sample_fails"] = fails[:40]
# typos that are themselves real words: the checker leaves them alone
R["typo_is_a_word_pct"] = round(100 * sum(w in C for r, w in T) / len(T), 1)
for w in ["teh", "speling", "korrectud", "recieve", "definately", "acess", "becuase", "thier", "wierd", "untill"]:
    R.setdefault("demo", {})[w] = dict(fix=fix_freq(w), n_cands=len(cands(w)),
                                       top=sorted(((x, C[x]) for x in cands(w)), key=lambda x: (-x[1], x[0]))[:5])
json.dump(R, open(os.path.join(ROOT, "results.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("sample_fixes", "sample_fails")}, indent=1))
print("FAILS", fails[:40])
