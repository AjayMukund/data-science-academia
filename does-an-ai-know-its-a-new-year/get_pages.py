"""Download Wikipedia's article for each year 2005-2025 (CC BY-SA 4.0) and the Nobel laureates (CC0) into download/."""
import json, os, time, urllib.error, urllib.request
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download"); os.makedirs(D, exist_ok=True)
WIKI = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles=%d"
URLS = {"y%d.json" % y: WIKI % y for y in range(2005, 2026)}
URLS["prize.json"] = "https://api.nobelprize.org/v1/prize.json"
for name, url in URLS.items():
    p = os.path.join(D, name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers={"User-Agent": "year-pages-download/1.0"})
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(req, timeout=60).read()
                break
            except urllib.error.HTTPError as e:      # Wikipedia limits fast downloads: wait as long as it asks
                if e.code != 429 or attempt == 4:
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 30))
        json.loads(data)
        open(p, "wb").write(data); time.sleep(3)
    print(name, os.path.getsize(p))
