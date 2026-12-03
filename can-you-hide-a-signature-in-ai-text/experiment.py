"""
experiment.py - can you hide a secret signature inside AI text? A green-list watermark, measured.

The watermark (Kirchenbauer et al. 2023, "A Watermark for Large Language Models"): before every word-piece, the
previous piece and a secret key pick a random quarter of the vocabulary (the "green list"). The AI gets a small nudge
(+2.0 to the score of every green piece) and still writes freely. A reader without the key sees normal text; a
checker with the key counts green pieces. Unmarked text lands ~25% green by chance; marked text far more.
z = (green - 0.25 n) / sqrt(n * 0.25 * 0.75); flag when z > 4 (about 1 in 30,000 by chance).

Writer: Qwen2.5-0.5B-Instruct (Apache 2.0), its own default sampling (temperature 0.7, top-p 0.8, top-k 20,
repetition penalty 1.05), the same prompts and 50 topics as research_data/ai_detector. Human text: those 50
Wikipedia openings (CC BY-SA 4.0, ai_detector/out/human.json). Unmarked AI: ai_detector/out/ai.json ("shipped"; run its generate_ai.py first).

  1. 50 marked paragraphs: how many caught? 50 human, 50 unmarked AI: how many wrongly flagged?
  2. The Moon followed: green share, z, and how z grows with length (first 10 / 25 / 50 / all pieces).
  3. The twist: a second AI (the same model, no watermark) rewrites each marked paragraph "in its own words".
     How many are still caught? And a light edit: every 5th word swapped for a synonym-free neighbour (deleted).
Writes out/results.json, out/texts.json.     python experiment.py --models <hf cache folder>
"""
import argparse, json, math, os, re, sys
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True)
ap.add_argument("--n", type=int, default=50)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
AD = next(os.path.join(os.path.dirname(HERE), d) for d in ("ai_detector", "can-a-computer-tell-if-ai-wrote-this")
          if os.path.isdir(os.path.join(os.path.dirname(HERE), d)))


def _find(name):
    """the AI Detector experiment's files: out/ after its own run, data/ in the shared repo"""
    return next(p for p in (os.path.join(AD, "out", name), os.path.join(AD, "data", name)) if os.path.exists(p))
sys.path.insert(0, AD)
from topics import TOPICS
torch.set_grad_enabled(False); torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

M = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(M, cache_dir=a.models)
model = AutoModelForCausalLM.from_pretrained(M, cache_dir=a.models, torch_dtype=torch.float32).eval()
V = model.config.vocab_size
KEY, GAMMA, DELTA, Z_FLAG = 15485863, 0.25, 2.0, 4.0
_cache = {}


def green(prev):
    """The green list after piece `prev`: a quarter of the vocabulary, chosen by the key and `prev`."""
    if prev not in _cache:
        g = torch.Generator().manual_seed(KEY * int(prev) % (2 ** 63 - 1))
        m = torch.zeros(V, dtype=torch.bool); m[torch.randperm(V, generator=g)[:int(GAMMA * V)]] = True
        _cache[prev] = m
        if len(_cache) > 20000:
            _cache.clear()
    return _cache[prev]


class Mark(LogitsProcessor):
    def __call__(self, ids, scores):
        scores[0, green(int(ids[0, -1]))[:scores.shape[1]]] += DELTA
        return scores


def check(text, upto=None):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if upto:
        ids = ids[:upto + 1]
    n = len(ids) - 1
    g = sum(bool(green(p)[t]) for p, t in zip(ids, ids[1:]))
    z = (g - GAMMA * n) / math.sqrt(n * GAMMA * (1 - GAMMA)) if n else 0.0
    return dict(pieces=n, green=g, share=g / max(n, 1), z=z, flagged=z > Z_FLAG)


def trim(t):
    t = re.sub(r"\s+", " ", t.replace("*", "").replace("#", "")).strip()
    keep, n = [], 0
    for s in re.split(r"(?<=[.!?])\s+", t):
        w = len(s.split())
        if n and n + w > 110:
            break
        keep.append(s); n += w
    return " ".join(keep)


SHIPPED = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05)


def write(prompt, seed, marked):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt")
    torch.manual_seed(seed)
    out = model.generate(ids, do_sample=True, max_new_tokens=190, **SHIPPED,
                         logits_processor=LogitsProcessorList([Mark()]) if marked else None)
    return trim(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


human = {h["topic"]: h for h in json.load(open(_find("human.json"), encoding="utf-8"))}
plain = {r["topic"]: r for r in json.load(open(_find("ai.json"), encoding="utf-8"))}
texts, R = [], {"key": KEY, "gamma": GAMMA, "delta": DELTA, "z_flag": Z_FLAG}
for i, t in enumerate(TOPICS[:a.n]):
    title = human[t]["title"]
    m = write(f"Write one paragraph of about 100 words for an encyclopedia about: {title}.", 1000 + i, True)
    para = write("Rewrite this paragraph in your own words. Keep the meaning, change the wording.\n\n" + m,
                 5000 + i, False)
    words = m.split(); edit = " ".join(w for k, w in enumerate(words) if k % 5 != 4)
    row = dict(topic=t, title=title, marked=m, rewritten=para, edited=edit,
               human=human[t].get("text") or human[t].get("paragraph"), plain=plain[t].get("shipped"))
    row["checks"] = {k: check(row[k]) for k in ("marked", "rewritten", "edited", "human", "plain") if row[k]}
    texts.append(row)
    print(i + 1, t, {k: round(v["z"], 1) for k, v in row["checks"].items()}, flush=True)
    json.dump(texts, open(os.path.join(OUT, "texts.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

for k in ("marked", "rewritten", "edited", "human", "plain"):
    c = [r["checks"][k] for r in texts if k in r["checks"]]
    R[k] = dict(n=len(c), flagged=sum(x["flagged"] for x in c),
                median_share=sorted(x["share"] for x in c)[len(c) // 2],
                median_z=sorted(x["z"] for x in c)[len(c) // 2], min_z=min(x["z"] for x in c),
                max_z=max(x["z"] for x in c))
moon = next(r for r in texts if "moon" in r["topic"].lower())
R["moon"] = {k: moon["checks"][k] for k in moon["checks"]}
R["moon"]["by_length"] = {n: check(moon["marked"], n) for n in (10, 25, 50)}
R["moon"]["text"] = moon["marked"]
json.dump(R, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in R.items() if k != "moon"}, indent=1)); print(json.dumps(R["moon"], indent=1))
