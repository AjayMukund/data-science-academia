"""Download the Wikibooks Cookbook recipes (CC BY-SA 4.0) through the MediaWiki API.

Every page in the Cookbook namespace (102) whose wikitext has an Ingredients heading; keeps the title, the
ingredient lines and the first 600 characters of the procedure. Polite: one request at a time, a pause between.

    python fetch_cookbook.py            # a few minutes; writes download/cookbook.json
"""
import json, os, re, time, urllib.parse, urllib.request

API = "https://en.wikibooks.org/w/api.php"
UA = {"User-Agent": "dsa-research/1.0 (educational data analysis)"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download")
os.makedirs(OUT, exist_ok=True)


def get(params):
    for attempt in range(8):
        try:
            req = urllib.request.Request(API, data=urllib.parse.urlencode(params).encode(), headers=UA)
            return json.load(urllib.request.urlopen(req, timeout=60))
        except Exception as e:
            print('retry', repr(e)[:200], flush=True); time.sleep(20 * (attempt + 1))
    raise RuntimeError("API failed")


titles, cont = [], {}
while True:
    d = get({"action": "query", "list": "allpages", "apnamespace": 102, "aplimit": 500, "apfilterredir": "nonredirects",
             "format": "json", **cont})
    titles += [p["title"] for p in d["query"]["allpages"]]
    if "continue" not in d:
        break
    cont = d["continue"]; time.sleep(0.5)
print(len(titles), "Cookbook pages", flush=True)


def clean(s):
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)          # [[a|b]] -> b
    s = re.sub(r"\{\{[^}]*\}\}", "", s); s = re.sub(r"'{2,}", "", s); s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", s).strip()


recipes = []
for i in range(0, len(titles), 50):
    d = get({"action": "query", "prop": "revisions", "rvprop": "content", "rvslots": "main", "format": "json",
             "titles": "|".join(titles[i:i + 50])})
    for p in d["query"]["pages"].values():
        try:
            txt = p["revisions"][0]["slots"]["main"]["*"]
        except (KeyError, IndexError):
            continue
        m = re.search(r"==\s*Ingredients\s*==(.*?)(?:\n==[^=]|\Z)", txt, re.S | re.I)
        if not m:
            continue
        ing = [clean(l.lstrip("*#|- ")) for l in m.group(1).splitlines() if l.strip().startswith(("*", "#", "|"))]
        ing = [x for x in ing if x and not x.startswith(("!", "{", "-"))]
        if len(ing) < 2:
            continue
        pm = re.search(r"==\s*(?:Procedure|Method|Directions|Instructions|Preparation)\s*==(.*?)(?:\n==[^=]|\Z)", txt, re.S | re.I)
        recipes.append({"title": p["title"].split(":", 1)[1], "ingredients": ing,
                        "procedure": clean(pm.group(1))[:600] if pm else ""})
    print(i + 50, len(recipes), flush=True)
    time.sleep(2.0)
json.dump(recipes, open(os.path.join(OUT, "cookbook.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("recipes:", len(recipes))
