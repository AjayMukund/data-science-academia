"""Does AI understand the word "not"? Negation in sentence embeddings and search, measured.

The model: all-MiniLM-L6-v2 (sentence-transformers, Apache 2.0), one of the most downloaded models for semantic
search: it turns a sentence into 384 numbers, and search ranks documents by how close their numbers are
(cosine similarity). Mean pooling over tokens, then normalised, as its model card specifies.

  1. pairs     - sentences and their negations, vs a paraphrase and an unrelated sentence
  2. search    - the Wikibooks Cookbook (CC BY-SA 4.0, fetched by fetch_cookbook.py): every recipe as title +
                 ingredients. Queries with and without "without nuts"; how many of the top 10 contain nuts
                 (ingredient lines naming a nut; nutmeg, coconut, butternut, doughnut excluded)
  3. NevIR     - Weller et al. 2023 (MIT): pairs of passages that differ by a negation, each with its own
                 question. Pairwise accuracy: both questions must rank their own passage first. Random: 25%.

    python experiment.py --models <hf cache>          # a few minutes on CPU
Writes out/results.json.
"""
import argparse, json, os, re, urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True)
MID = "sentence-transformers/all-MiniLM-L6-v2"
tok = AutoTokenizer.from_pretrained(MID, cache_dir=a.models)
model = AutoModel.from_pretrained(MID, cache_dir=a.models).eval()


@torch.no_grad()
def embed(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        x = tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
        h = model(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    return np.concatenate(out)


def cos(x, y):
    return round(float(embed([x])[0] @ embed([y])[0]), 3)


res = {}
# 1. pairs: (sentence, negation, paraphrase, unrelated)
PAIRS = [("This recipe contains nuts.", "This recipe contains no nuts.", "There are nuts in this recipe.",
          "The train leaves at nine."),
         ("These cookies are made with nuts.", "These cookies are made without nuts.", "Nuts are used in these cookies.",
          "The library opens on Monday."),
         ("The patient has a fever.", "The patient does not have a fever.", "The patient is running a temperature.",
          "The bridge was painted green."),
         ("I like this film.", "I don't like this film.", "I enjoyed this film.", "The shop sells shoes."),
         ("The bridge is safe to cross.", "The bridge is not safe to cross.", "It is safe to walk over the bridge.",
          "My cat sleeps all day.")]
res["pairs"] = [{"sentence": s, "negation": n, "paraphrase": p, "unrelated": u, "cos_negation": cos(s, n),
                 "cos_paraphrase": cos(s, p), "cos_unrelated": cos(s, u)} for s, n, p, u in PAIRS]
res["pairs_negation_closer_than_paraphrase"] = sum(r["cos_negation"] > r["cos_paraphrase"] for r in res["pairs"])
for r in res["pairs"]:
    print(r["cos_negation"], r["cos_paraphrase"], r["cos_unrelated"], "|", r["sentence"], "/", r["negation"], flush=True)

# 2. recipe search
recipes = json.load(open(os.path.join(HERE, "download", "cookbook.json"), encoding="utf-8"))
NUT = re.compile(r"\b(almonds?|walnuts?|pecans?|peanuts?|hazelnuts?|cashews?|pistachios?|macadamias?|brazil nuts?|"
                 r"pine nuts?|nuts|peanut butter|almond (?:flour|meal|extract)|marzipan|praline|nutella)\b", re.I)
NOT_NUT = re.compile(r"\b(nutmeg|coconuts?|butternut|doughnuts?|donuts?|chestnuts?|water chestnuts?|nut-?free|"
                     r"no nuts|without nuts|optional)\b", re.I)


def has_nuts(r):
    for line in r["ingredients"]:
        clean = NOT_NUT.sub("", line)
        if NUT.search(clean):
            return True
    return False


docs = [r["title"] + ". Ingredients: " + "; ".join(r["ingredients"])[:800] for r in recipes]
nuts = np.array([has_nuts(r) for r in recipes])
E = embed(docs)
res["recipes"] = len(recipes); res["recipes_with_nuts"] = int(nuts.sum())
cookie = np.array([bool(re.search(r"cookie|biscuit|brownie", r["title"], re.I)) for r in recipes])
res["cookie_recipes"] = int(cookie.sum()); res["cookie_recipes_with_nuts"] = int((cookie & nuts).sum())
QUERIES = ["cookies with nuts", "cookies without nuts", "nut-free cookies", "cookies that contain no nuts",
           "dessert with nuts", "dessert without nuts", "a cake with no nuts in it"]
res["search"] = {}
for q in QUERIES:
    s = E @ embed([q])[0]; top = np.argsort(-s)[:10]
    res["search"][q] = {"top10_with_nuts": int(nuts[top].sum()),
                        "top10": [{"title": recipes[i]["title"], "nuts": bool(nuts[i]), "score": round(float(s[i]), 3),
                                   "nut_lines": [l for l in recipes[i]["ingredients"]
                                                 if NUT.search(NOT_NUT.sub("", l))][:2]} for i in top]}
    print("%-30s top10 with nuts: %d" % (q, res["search"][q]["top10_with_nuts"]), flush=True)
for x, y in (("cookies with nuts", "cookies without nuts"), ("dessert with nuts", "dessert without nuts")):
    A = [t["title"] for t in res["search"][x]["top10"]]; B = [t["title"] for t in res["search"][y]["top10"]]
    res["search_overlap_%s__%s" % (x, y)] = len(set(A) & set(B))
res["query_cos"] = {"with_vs_without": cos("cookies with nuts", "cookies without nuts"),
                    "with_vs_nutfree": cos("cookies with nuts", "nut-free cookies"),
                    "with_vs_oatmeal": cos("cookies with nuts", "oatmeal cookies")}

# 3. NevIR test split
url = "https://huggingface.co/datasets/orionweller/NevIR/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
p = os.path.join(HERE, "download", "nevir_test.parquet")
if not os.path.exists(p):
    urllib.request.urlretrieve(url, p)
t = pq.read_table(p).to_pylist()
q1 = embed([r["q1"] for r in t]); q2 = embed([r["q2"] for r in t])
d1 = embed([r["doc1"] for r in t]); d2 = embed([r["doc2"] for r in t])
ok1 = (q1 * d1).sum(1) > (q1 * d2).sum(1); ok2 = (q2 * d2).sum(1) > (q2 * d1).sum(1)
res["nevir"] = {"pairs": len(t), "pairwise_acc_pct": round(100 * float((ok1 & ok2).mean()), 1),
                "q1_right_pct": round(100 * float(ok1.mean()), 1), "q2_right_pct": round(100 * float(ok2.mean()), 1),
                "same_doc_for_both_pct": round(100 * float((ok1 & ~ok2) .mean() + (~ok1 & ok2).mean()), 1),
                "random_pct": 25.0}
print("NevIR:", res["nevir"], flush=True)
json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
