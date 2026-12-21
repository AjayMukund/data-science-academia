"""Why is the coldest day weeks after the shortest? NOAA 1991-2020 daily normals (NCEI normals-daily access CSVs,
downloaded to raw/), against the sunlight a flat patch of ground receives each day (top of atmosphere)."""
import csv, json, math, os, datetime as dt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
STATIONS = {"New York (Central Park)": "USW00094728", "San Francisco (airport)": "USW00023234", "Denver (airport)": "USW00003017"}
def insolation(lat, doy):  # daily-mean top-of-atmosphere W/m^2
    S0 = 1361; d = 23.44 * math.sin(math.radians(360 / 365 * (doy - 81)))
    phi, dl = math.radians(lat), math.radians(d)
    h0 = math.acos(max(-1, min(1, -math.tan(phi) * math.tan(dl))))
    e = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    return S0 / math.pi * e * (h0 * math.sin(phi) * math.sin(dl) + math.cos(phi) * math.cos(dl) * math.sin(h0))
def fetch(sid):
    """Download a station's normals once (NOAA NCEI public access files) into raw/."""
    path = os.path.join(HERE, "raw", sid + ".csv")
    if not os.path.exists(path):
        import urllib.request
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = "https://www.ncei.noaa.gov/data/normals-daily/1991-2020/access/%s.csv" % sid
        req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
        open(path, "wb").write(urllib.request.urlopen(req, timeout=60).read())
    return path
out = {}
for name, sid in STATIONS.items():
    fetch(sid)
    rows = list(csv.DictReader(open(os.path.join(HERE, "raw", sid + ".csv"))))
    lat = float(rows[0]["LATITUDE"])
    days, t = [], []
    for r in rows:
        m, d = int(r["month"]), int(r["day"])
        if (m, d) == (2, 29): continue
        days.append(dt.date(2027, m, d)); t.append(float(r["DLY-TAVG-NORMAL"]))
    t = np.array(t); doy = np.array([x.timetuple().tm_yday for x in days])
    sun = np.array([insolation(lat, k) for k in doy])
    cold, warm = int(np.argmin(t)), int(np.argmax(t))
    # a plateau: normals are smoothed and often flat over several days; report the run of minimum days
    cold_run = [str(days[i]) for i in np.where(t == t.min())[0]]
    warm_run = [str(days[i]) for i in np.where(t == t.max())[0]]
    darkest, brightest = int(np.argmin(sun)), int(np.argmax(sun))
    lag_c = (days[cold] - dt.date(2026 if days[cold].month < 6 else 2027, 12, 21)).days
    lag_w = (days[warm] - days[brightest]).days
    f2c = lambda f: round((f - 32) * 5 / 9, 1)
    out[name] = dict(station=sid, lat=lat, coldest=cold_run, coldest_F=float(t.min()), coldest_C=f2c(t.min()),
                     warmest=warm_run, warmest_F=float(t.max()), warmest_C=f2c(t.max()),
                     least_sun=str(days[darkest]), most_sun=str(days[brightest]),
                     lag_cold_days=lag_c, lag_warm_days=lag_w,
                     dec21_F=float(t[days.index(dt.date(2027, 12, 21))]), dec21_C=f2c(t[days.index(dt.date(2027, 12, 21))]),
                     series_F=[float(x) for x in t], sun_wm2=[round(float(x), 1) for x in sun])
    print(name, {k: v for k, v in out[name].items() if not k.startswith(("series", "sun_"))})
json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
