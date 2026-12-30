"""How long does it take to undo a 'scrambled' New York taxi number? Usage: python unhash.py
Medallion formats (TLC, as listed by Vijay Pandurangan in 2014): 5X55, XX555, XXX555. MD5 of the plain text, as in the 2014 release."""
import hashlib, itertools, json, string, time
D, U = string.digits, string.ascii_uppercase; F = {"5X55": (D, U, D, D), "XX555": (U, U, D, D, D), "XXX555": (U, U, U, D, D, D)}
secret = {"5X55": "7B82", "XX555": "SB417", "XXX555": "SBV106"}; target = {hashlib.md5(v.encode()).digest(): v for v in secret.values()}
n, t0, found, res = 0, time.perf_counter(), {}, {}
for name, parts in F.items():
    m, t1 = 0, time.perf_counter()
    for c in itertools.product(*parts):
        s = "".join(c); h = hashlib.md5(s.encode()).digest(); m += 1
        if h in target: found[s] = round(time.perf_counter() - t0, 3)
    n += m; res[name] = m; print(name, "%d codes in %.2f s" % (m, time.perf_counter() - t1))
T = time.perf_counter() - t0; print("every possible taxi number: %d in %.1f s; the three we hid came back after" % (n, T), found)
for v in secret.values(): print(v, "->", hashlib.md5(v.encode()).hexdigest())
json.dump(dict(formats=res, total=n, seconds=T, found=found), open("unhash.json", "w"), indent=1)
