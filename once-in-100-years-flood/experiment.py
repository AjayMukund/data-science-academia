"""What does a "once in 100 years" flood actually mean? The Thames at Kingston, 1883 onwards.
Data: UK National River Flow Archive (NRFA), station 39001 Thames at Kingston, gauged daily mean flow (m3/s), via the
NRFA web service. Open Government Licence. For each water year (October to September) we take the highest daily flow,
fit a Gumbel distribution (the textbook flood curve) by L-moments, and read off the flow with a 1% chance each year.
Then we check the record: how often big floods came, and how irregular the gaps were. Needs: numpy."""
import os, json, math, urllib.request
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
P = os.path.join(DL, "kingston_gdf.json")
if not os.path.exists(P) or os.path.getsize(P) == 0:
    url = "https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=json-object&data-type=gdf&station=39001"
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=120).read())
J = json.load(open(P, encoding="utf-8"))
ds = J["data-stream"]
days, flow = ds[0::2], np.array(ds[1::2], float)
assert len(days) == len(flow)
# water year: Oct-Sep, labelled by the year it ends in (water year 1895 = Oct 1894 - Sep 1895)
wy = np.array([int(d[:4]) + (1 if int(d[5:7]) >= 10 else 0) for d in days])
years = {}
for d, q, y in zip(days, flow, wy):
    years.setdefault(y, []).append((q, d))
full = {y: v for y, v in years.items() if len(v) >= 360}          # complete water years only
Y = [int(y) for y in sorted(full)]
amax = np.array([max(full[y])[0] for y in Y]); when = [max(full[y])[1] for y in Y]
n = len(Y)
# Gumbel by L-moments (Hosking): b0, b1 -> l1, l2; alpha = l2 / ln 2; xi = l1 - 0.5772 alpha
xs = np.sort(amax); b0 = xs.mean(); b1 = sum((i / (n - 1)) * xs[i] for i in range(n)) / n
l1, l2 = b0, 2 * b1 - b0
alpha = l2 / math.log(2); xi = l1 - 0.5772156649 * alpha
def q_T(T): return xi - alpha * math.log(-math.log(1 - 1 / T))
def T_of(q): return 1 / (1 - math.exp(-math.exp(-(q - xi) / alpha)))
Q = {T: round(q_T(T)) for T in (2, 10, 30, 100)}
order = np.argsort(-amax)
top = [{"water_year": Y[i], "date": when[i], "flow": int(amax[i]), "rank": r + 1, "plotting_T": round((n + 1) / (r + 1), 1),
        "fitted_T": round(T_of(amax[i]))} for r, i in enumerate(order[:10])]
over = lambda q: [Y[i] for i in range(n) if amax[i] >= q]
o10, o100 = over(Q[10]), over(Q[100])
gaps10 = np.diff(o10)
R = {"station": "39001 Thames at Kingston", "first_day": days[0], "last_day": days[-1], "days": len(days),
     "water_years": n, "first_wy": Y[0], "last_wy": Y[-1], "gumbel": {"xi": round(xi, 1), "alpha": round(alpha, 1)},
     "flow_for_T": Q, "median_annual_max": int(np.median(amax)), "top10": top,
     "years_over_Q10": [int(y) for y in o10], "gaps_Q10": [int(g) for g in gaps10], "years_over_Q100": [int(y) for y in o100],
     "chance_at_least_one": {str(k): round(1 - 0.99 ** k, 3) for k in (1, 10, 30, 50, 100, 200)},
     "amax": {str(y): int(a) for y, a in zip(Y, amax)}}
# split-half check: fit 1st half and 2nd half separately
def fit(a):
    s = np.sort(a); m = len(s); c0 = s.mean(); c1 = sum((i / (m - 1)) * s[i] for i in range(m)) / m
    al = (2 * c1 - c0) / math.log(2); x0 = c0 - 0.5772156649 * al
    return round(x0 - al * math.log(-math.log(0.99)))
half = n // 2
R["q100_first_half"] = {"years": [Y[0], Y[half - 1]], "q100": fit(amax[:half])}
R["q100_second_half"] = {"years": [Y[half], Y[-1]], "q100": fit(amax[half:])}
R["q100_without_1894"] = fit(np.array([a for y, a in zip(Y, amax) if y != 1895]))
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
for k, v in R.items():
    if k != "amax": print(k, v)
