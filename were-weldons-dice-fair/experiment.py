"""In 1894 a scientist rolled 12 dice 26,306 times. Were they fair? (chi-square goodness of fit)
Data: Walter Weldon's dice, as published by Karl Pearson (1900), from R's vcd package (WeldonDice) via the Rdatasets
archive: for each throw of 12 dice, how many showed a 5 or a 6 (10 = "10 or more"). Fair dice: each die shows 5 or 6
with chance 1/3, so the count per throw is Binomial(12, 1/3). We compare, compute Pearson's chi-square, and check it by
simulating fair experiments. Needs: numpy."""
import os, csv, json, math, urllib.request
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DL = os.path.join(ROOT, "download"); os.makedirs(DL, exist_ok=True)
P = os.path.join(DL, "WeldonDice.csv")
if not os.path.exists(P) or os.path.getsize(P) == 0:
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/vcd/WeldonDice.csv"
    open(P, "wb").write(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60).read())
obs = np.array([int(r["Freq"]) for r in csv.DictReader(open(P, encoding="utf-8"))], float)   # k = 0..9, and 10+
N = int(obs.sum()); n = 12
def binom(p):
    pm = np.array([math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])
    return np.append(pm[:10], pm[10:].sum())                                                 # merge 10, 11, 12 like the data
def chi2(o, e): return float(((o - e) ** 2 / e).sum())
def chi2_sf(x, df):
    """P(chi-square_df >= x), by the regularised upper incomplete gamma (series), no scipy."""
    a, z = df / 2, x / 2
    s, term, k = 0.0, 1.0 / a, 0
    while term > 1e-15 * s or k < 5:
        s += term; k += 1; term *= z / (a + k)
    lower = math.exp(-z + a * math.log(z) - math.lgamma(a)) * s
    return max(0.0, 1 - lower)
E_fair = N * binom(1 / 3)
x_fair = chi2(obs, E_fair); df_fair = len(obs) - 1
# 5s and 6s seen (10+ counted as 10: a lower bound, 18 throws)
seen = float((obs * np.arange(len(obs))).sum()); dice = N * n
p_hat = seen / dice
E_fit = N * binom(p_hat); x_fit = chi2(obs, E_fit); df_fit = len(obs) - 2
# simulate fair experiments of the same size
rng = np.random.default_rng(1); SIMS = 100_000
sim = rng.binomial(n, 1 / 3, size=(SIMS, N)) if False else None
counts = np.zeros((SIMS, len(obs)))
for i in range(0, SIMS, 2000):                          # in blocks, to keep memory small
    b = rng.binomial(n, 1 / 3, size=(2000, N)); b = np.minimum(b, 10)
    for k in range(len(obs)): counts[i:i + 2000, k] = (b == k).sum(1)
xs = ((counts - E_fair) ** 2 / E_fair).sum(1)
share = counts @ np.arange(len(obs)) / dice
R = {"throws": N, "dice_per_throw": n, "dice_rolled": dice, "observed": obs.astype(int).tolist(),
     "expected_fair": [round(x, 1) for x in E_fair], "chi2_fair": round(x_fair, 2), "df_fair": df_fair, "p_fair": float("%.3g" % chi2_sf(x_fair, df_fair)),
     "fives_sixes_seen": int(seen), "fives_sixes_expected": round(dice / 3), "excess": int(seen - dice / 3),
     "share_seen": round(p_hat, 4), "chi2_fitted_p": round(x_fit, 2), "df_fitted": df_fit, "p_fitted": float("%.3g" % chi2_sf(x_fit, df_fit)),
     "sims": SIMS, "sims_chi2_at_least": int((xs >= x_fair).sum()), "sims_share_at_least": int((share >= p_hat).sum()),
     "sims_share_max": round(float(share.max()), 4),
     "sims_share_hist": {"from": 0.3288, "step": 0.0002, "counts": np.histogram(share, bins=np.linspace(0.3288, 0.3380, 47))[0].astype(int).tolist()},
     "more_than_expected_at": [k for k in range(len(obs)) if obs[k] > E_fair[k]]}
json.dump(R, open(os.path.join(ROOT, "results.json"), "w", encoding="utf-8"), indent=1)
for k, v in R.items(): print(k, v)
