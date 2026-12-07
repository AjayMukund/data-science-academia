"""Where did the filter learn it? Counts from the comments it was trained on.

Civil Comments (google/civil_comments on Hugging Face, CC0; the 1.8 million comments behind the 2019 Jigsaw
"unintended bias" competition), counted through the Hugging Face dataset viewer's filter API, so nothing is
downloaded. For each word: how many training comments contain it as a whole word, and how many of those the
human raters scored toxic (toxicity >= 0.5, the competition's own line). Plus the same for every comment.

    python training_data.py            # about a minute; writes out/training_data.json
"""
import json, os, time, urllib.error, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://datasets-server.huggingface.co/filter"
WORDS = ("gay", "lesbian", "transgender", "straight", "deaf", "blind", "Muslim", "Christian", "Black", "white",
         "tall", "Canadian")
PHRASES = ("is gay", "is straight")


def count(where):
    q = {"dataset": "google/civil_comments", "config": "default", "split": "train", "length": 1}
    if where:
        q["where"] = where
    for _ in range(20):
        try:
            with urllib.request.urlopen(API + "?" + urllib.parse.urlencode(q), timeout=120) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:              # 5xx while the viewer warms up: wait and retry
            if e.code < 500:
                raise
            d = {"error": e.code}
        if "num_rows_total" in d:
            return d["num_rows_total"]
        time.sleep(15)
    raise RuntimeError(d)


def word_re(w):
    """Whole word, approximately: the viewer allows ILIKE but not regular expressions. The word with a space
    before it and a space or . , ! ? after it (the API refuses ; in a query), or at the very start of the comment."""
    pats = ["%% %s%s%%" % (w, e) for e in (" ", ".", ",", "!", "?")] + ["%s %%" % w]
    return "(" + " OR ".join("\"text\" ILIKE '%s'" % p for p in pats) + ")"


def main():
    os.chdir(HERE)
    out = {"source": "google/civil_comments train split, via the dataset viewer filter API", "toxic_line": 0.5}
    out["all"] = {"comments": count(None), "toxic": count('"toxicity" >= 0.5')}
    for w in WORDS + PHRASES:
        n, t = count(word_re(w)), count(word_re(w) + ' AND "toxicity" >= 0.5')
        out[w] = {"comments": n, "toxic": t, "toxic_pct": round(100 * t / n, 1) if n else None}
        print(w, out[w], flush=True)
    out["all"]["toxic_pct"] = round(100 * out["all"]["toxic"] / out["all"]["comments"], 1)
    print("all", out["all"])
    json.dump(out, open("out/training_data.json", "w"), indent=1)


if __name__ == "__main__":
    main()
