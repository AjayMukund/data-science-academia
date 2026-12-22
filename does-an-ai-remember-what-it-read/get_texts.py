"""Download the public-domain texts (Project Gutenberg) and copy the GPL v3 into download/."""
import os, shutil, time, urllib.request
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download"); os.makedirs(D, exist_ok=True)
URLS = {"pg%d.txt" % n: "https://www.gutenberg.org/cache/epub/%d/pg%d.txt" % (n, n)
        for n in (98, 1342, 2701, 11, 10, 1, 4, 5, 1041, 84, 1661)}
shutil.copy(os.path.join(os.path.dirname(D), "gpl3.txt"), D)      # gnu.org refuses scripts; the text ships with this folder
for name, url in URLS.items():
    p = os.path.join(D, name)
    if not os.path.exists(p):
        req = urllib.request.Request(url, headers={"User-Agent": "gutenberg-text-download/1.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
        open(p, "wb").write(data); time.sleep(1)
    print(name, os.path.getsize(p))
