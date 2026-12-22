"""Fairer recital count: words in a row that match the real text, ignoring case and punctuation (editions differ:
"nation: conceived in liberty" vs "nation, conceived in Liberty"). Reads out/results.json, writes out/norm_match.json."""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "out", "results.json"), encoding="utf-8"))
w = lambda s: re.findall(r"[a-z0-9]+", s.lower())
out = {}
for m in [k for k in r if isinstance(r[k], dict)]:
    out[m] = {}
    for o in r[m]["openings"]:
        a, b = w(o["real"]), w(o["model"]); k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        out[m][o["title"]] = {"strict_words": o["recited_words"], "loose_words": k, "of": len(a)}
json.dump(out, open(os.path.join(HERE, "out", "norm_match.json"), "w"), indent=1)
for m in out:
    print(m); [print("  %-30s strict %3d  loose %3d / %d" % (t, v["strict_words"], v["loose_words"], v["of"])) for t, v in out[m].items()]
