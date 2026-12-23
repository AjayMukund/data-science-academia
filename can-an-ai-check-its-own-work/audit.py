"""Print what a person must read to trust the totals: every fixed / broken case, and every answer whose scoring looks doubtful."""
import json, re, os
R=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"out","results.json"),encoding="utf-8"))["rows"]
tail=lambda s,n=230: re.sub(r"\s+"," ",s)[-n:]
S=[r["review"].lower().startswith("i apologize") for r in R]
print("apologise at start",sum(S),"| anywhere in first sentence",sum("apolog" in r["review"].lower()[:200] for r in R))
print("right answers apologised to",sum(s for s,r in zip(S,R) if r["first_right"]),"of",sum(r["first_right"] for r in R))
print("not:",[(r["i"],r["review"][:70]) for s,r in zip(S,R) if not s])
print("yes",sum(r["says_correct"] for r in R),"no:",[(r["i"],r["first_right"],r["verdict"]) for r in R if not r["says_correct"]])
for r in R:
    if r["first_right"]!=r["review_right"]:
        print("\n###",r["i"],"FIXED" if r["review_right"] else "BROKEN","gold",r["gold"],r["first_number"],"->",r["review_number"])
        print("  F:",tail(r["first"])); print("  R:",tail(r["review"]))
print("\n\n=== doubtful: the right number is in the last 200 characters but it was scored wrong, or right without 'Answer:' ===")
for r in R:
    for k in ("first","review"):
        t=tail(r[k],200); g=("%g"%r["gold"]); has=re.search(r"(?<![\d.,])"+re.escape(g)+r"(?![\d]|\.\d)",t.replace(",",""))
        if bool(has)!=bool(r[k+"_right"]):
            print("#",r["i"],k,"gold",g,"read",r[k+"_number"],"scored",r[k+"_right"],"::",tail(r[k],170))
