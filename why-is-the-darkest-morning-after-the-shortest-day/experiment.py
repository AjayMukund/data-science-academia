"""Why the darkest morning comes after the shortest day. NOAA solar-position equations
(the NOAA Solar Calculator spreadsheet), sunrise/sunset at zenith 90.833 deg, local clock time."""
import json, math, datetime as dt
def sun(date, lat, lon, tz):
    jd = date.toordinal() + 1721424.5 + 0.5 - tz/24          # local noon
    T = (jd - 2451545)/36525
    L0 = (280.46646 + T*(36000.76983 + 0.0003032*T)) % 360
    M = 357.52911 + T*(35999.05029 - 0.0001537*T)
    e = 0.016708634 - T*(0.000042037 + 0.0000001267*T)
    Mr = math.radians(M)
    C = math.sin(Mr)*(1.914602 - T*(0.004817 + 0.000014*T)) + math.sin(2*Mr)*(0.019993 - 0.000101*T) + math.sin(3*Mr)*0.000289
    lam = L0 + C - 0.00569 - 0.00478*math.sin(math.radians(125.04 - 1934.136*T))
    eps0 = 23 + (26 + (21.448 - T*(46.815 + T*(0.00059 - T*0.001813)))/60)/60
    eps = eps0 + 0.00256*math.cos(math.radians(125.04 - 1934.136*T))
    dec = math.degrees(math.asin(math.sin(math.radians(eps))*math.sin(math.radians(lam))))
    y = math.tan(math.radians(eps/2))**2
    L0r = math.radians(L0)
    eot = 4*math.degrees(y*math.sin(2*L0r) - 2*e*math.sin(Mr) + 4*e*y*math.sin(Mr)*math.cos(2*L0r)
                         - 0.5*y*y*math.sin(4*L0r) - 1.25*e*e*math.sin(2*Mr))
    ha = math.degrees(math.acos(math.cos(math.radians(90.833))/(math.cos(math.radians(lat))*math.cos(math.radians(dec)))
                                - math.tan(math.radians(lat))*math.tan(math.radians(dec))))
    noon = 720 - 4*lon - eot + tz*60
    return dict(rise=noon - 4*ha, set=noon + 4*ha, noon=noon, day=8*ha, eot=eot)
def hm(m): m = round(m*60)/60; return f"{int(m//60):02d}:{int(m%60):02d}:{int(round((m%1)*60)):02d}"
cities = {"London": (51.5074, -0.1278, 0), "Chennai": (13.0827, 80.2707, 5.5)}
out = {}
for name, (lat, lon, tz) in cities.items():
    days = [dt.date(2026, 11, 1) + dt.timedelta(d) for d in range(110)]
    rows = [(d, sun(d, lat, lon, tz)) for d in days]
    short = min(rows, key=lambda r: r[1]["day"]); early_set = min(rows, key=lambda r: r[1]["set"])
    late_rise = max(rows, key=lambda r: r[1]["rise"])
    pick = {k: {"date": str(d), "rise": hm(s["rise"]), "set": hm(s["set"]), "noon": hm(s["noon"]),
                "day": hm(s["day"]), "eot_min": round(s["eot"], 2)}
            for k, (d, s) in dict(shortest=short, earliest_sunset=early_set, latest_sunrise=late_rise).items()}
    for d in ("2026-12-21", "2027-01-01"):
        s = sun(dt.date.fromisoformat(d), lat, lon, tz)
        pick[d] = {"rise": hm(s["rise"]), "set": hm(s["set"]), "noon": hm(s["noon"]), "day": hm(s["day"])}
    out[name] = pick
    print(name); [print("  ", k, v) for k, v in pick.items()]
json.dump(out, open("results.json", "w"), indent=1)

# daily series for the scene's charts (minutes after midnight, local clock)
series = {}
for name, (lat, lon, tz) in cities.items():
    d0 = dt.date(2026, 11, 1)
    series[name] = {"start": str(d0), "rise": [], "set": [], "noon": []}
    for d in range(107):                                   # 1 Nov 2026 .. 15 Feb 2027
        s = sun(d0 + dt.timedelta(d), lat, lon, tz)
        for k in ("rise", "set", "noon"):
            series[name][k].append(round(s[k], 2))
out["series"] = series
json.dump(out, open("results.json", "w"), indent=1)
