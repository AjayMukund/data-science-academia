"""Fetch the photos listed in sources.json from Wikimedia Commons, 960 dots wide. Usage: python get_photos.py <folder>"""
import json, os, sys, time, urllib.parse, urllib.request

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
for name, (title, page) in json.load(open(os.path.join(here, "sources.json"), encoding="utf-8")).items():
    path = os.path.join(out, name + ".jpg")
    if os.path.exists(path):
        continue
    url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(title[5:]) + "?width=960"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "photo-fetch-example/1.0"}), timeout=60) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    print(name, len(data), title[5:])
    time.sleep(2)      # be gentle with a free service
