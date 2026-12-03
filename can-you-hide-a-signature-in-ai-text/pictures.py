"""
pictures.py - the word-pieces of the Moon paragraphs, each marked green or not, for the video.
Same key, quarter and green-list rule as experiment.py (needs only the tokenizer and the model's vocabulary size).
Writes out/moon_tokens.json and out/z_all.json.      python pictures.py --models <hf cache folder>
"""
import argparse, json, math, os
import torch
from transformers import AutoTokenizer, AutoConfig

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
M = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(M, cache_dir=a.models)
V = AutoConfig.from_pretrained(M, cache_dir=a.models).vocab_size
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
KEY, GAMMA = R["key"], R["gamma"]


def green(prev):
    g = torch.Generator().manual_seed(KEY * int(prev) % (2 ** 63 - 1))
    m = torch.zeros(V, dtype=torch.bool); m[torch.randperm(V, generator=g)[:int(GAMMA * V)]] = True
    return m


def pieces(text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    out = [{"t": tok.decode([ids[0]]), "g": None}]
    for p, t in zip(ids, ids[1:]):
        out.append({"t": tok.decode([t]), "g": bool(green(p)[t])})
    return out


texts = json.load(open(os.path.join(OUT, "texts.json"), encoding="utf-8"))
moon = next(r for r in texts if r["topic"] == "Moon")
res = {k: pieces(moon[k]) for k in ("marked", "plain", "human", "rewritten")}
for k, v in res.items():
    g = sum(1 for x in v if x["g"]); n = len(v) - 1
    print(k, n, g, round((g - GAMMA * n) / math.sqrt(n * GAMMA * (1 - GAMMA)), 2))
json.dump(res, open(os.path.join(OUT, "moon_tokens.json"), "w", encoding="utf-8"), indent=0, ensure_ascii=False)
z = {k: [r["checks"][k]["z"] for r in texts if k in r["checks"]] for k in ("marked", "plain", "human", "rewritten")}
json.dump(z, open(os.path.join(OUT, "z_all.json"), "w"), indent=0)
