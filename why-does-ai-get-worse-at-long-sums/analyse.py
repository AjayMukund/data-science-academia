"""What the wrong answers look like: reads out/answers.json (from experiment.py), writes out/analysis.json.

- near misses: wrong answers on 2-5 digit sums that are one digit off by one (a difference of 1, 10, 100 ...)
- no-carry sums: 3-digit sums that need no carrying, right or wrong, and what each miss was

    python analyse.py
"""
import json


def carries(a, b):
    c = n = 0
    while a or b:
        s = a % 10 + b % 10 + c
        c = int(s > 9)
        n += c
        a //= 10
        b //= 10
    return n


def one_digit_off(r):
    d = abs(r["got"] - r["truth"])
    return d > 0 and str(d).strip("0") == "1"


d = json.load(open("out/answers.json", encoding="utf-8"))
wrong = [d["add%d_%d" % (n, i)] for n in range(2, 6) for i in range(100)
         if not d["add%d_%d" % (n, i)]["right"] and d["add%d_%d" % (n, i)]["got"] is not None]
off1 = [r for r in wrong if one_digit_off(r)]
wide = [d["add%d_%d" % (n, i)] for n in range(2, 10) for i in range(100)
        if not d["add%d_%d" % (n, i)]["right"] and d["add%d_%d" % (n, i)]["got"] is not None]
wide1 = [r for r in wide if one_digit_off(r)]
nc = [d["add3_%d" % i] for i in range(100) if carries(d["add3_%d" % i]["a"], d["add3_%d" % i]["b"]) == 0]
res = {"short_wrong": len(wrong), "short_one_digit_off_by_one": len(off1),
       "short_too_high": sum(r["got"] > r["truth"] for r in off1),
       "wide_2to9_wrong": len(wide), "wide_2to9_one_digit_off_by_one": len(wide1),
       "wide_2to9_too_high": sum(r["got"] > r["truth"] for r in wide1),
       "nocarry3_total": len(nc), "nocarry3_right": sum(r["right"] for r in nc),
       "nocarry3_misses": [{"a": r["a"], "b": r["b"], "truth": r["truth"], "got": r["got"]} for r in nc if not r["right"]]}
json.dump(res, open("out/analysis.json", "w"), indent=1)
print(json.dumps(res, indent=1))
