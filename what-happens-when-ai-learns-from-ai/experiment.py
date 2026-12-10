"""What happens when AI learns from AI? Model collapse, measured (after Shumailov et al., Nature 2024).

Generation 0: GPT-2 small (124M, pretrained) is fine-tuned on real Wikipedia text (WikiText-2, CC BY-SA 3.0).
It then writes a new corpus of the same size. Generation 1: a fresh GPT-2 is fine-tuned on THAT writing only,
writes the next corpus, and so on. From generation 1 on, no real text is in the training data: each block of
the next corpus is 128 tokens the current model wrote, prompted with the first 16 tokens of a block of the
corpus it was trained on (so even the prompts are machine-written after round 1).

Per generation:
  real_ppl  - perplexity on real held-out Wikipedia text (WikiText-2 test): how well it still predicts real writing
  own_ppl   - perplexity on the corpus it was trained on: how sure it is of what it learned from
  corpus stats for the text it was trained on: distinct words, words used once, share of the 100 most common
              words, repeated 4-word phrases, and how many of a fixed list of rarer words still appear
  sample    - the same opening, continued with the same random seed

    python experiment.py --data <folder with train.parquet and test.parquet> --tokens 80000 --gens 5   # about 2 hours on CPU
Writes out/results.json and out/corpus_<g>.txt.
"""
import argparse, collections, json, math, os, re, time
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--models", default=None)
ap.add_argument("--tokens", type=int, default=120000)
ap.add_argument("--gens", type=int, default=6)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(a.threads); torch.manual_seed(0)
BLOCK, PROMPT, BATCH, GEN_BATCH, LR = 128, 16, 8, 24, 5e-5
OPENING = "The castle was built in the"

tok = AutoTokenizer.from_pretrained("openai-community/gpt2", cache_dir=a.models)
tok.pad_token = tok.eos_token


def read(split):
    lines = pq.read_table(os.path.join(a.data, split + ".parquet")).column("text").to_pylist()
    return "".join(l for l in lines if l.strip() and not l.strip().startswith("="))


real_ids = tok(read("train"))["input_ids"][:a.tokens]
test_ids = tok(read("test"))["input_ids"][:30000]
blocks = [real_ids[i:i + BLOCK] for i in range(0, len(real_ids) - BLOCK + 1, BLOCK)]
test_blocks = [test_ids[i:i + BLOCK] for i in range(0, len(test_ids) - BLOCK + 1, BLOCK)]


def words(text):
    return re.findall(r"[a-z]+", text.lower())


real_counts = collections.Counter(words(tok.decode(real_ids)))
# a fixed list of rarer words: used 3-5 times in the real training text, alphabetic, 6+ letters
RARE = sorted(w for w, c in real_counts.items() if 3 <= c <= 5 and len(w) >= 6)


def corpus_stats(blks):
    text = tok.decode([t for b in blks for t in b])
    w = words(text); c = collections.Counter(w)
    grams = collections.Counter(zip(w, w[1:], w[2:], w[3:]))
    top100 = sum(n for _, n in c.most_common(100))
    return {"words": len(w), "distinct": len(c), "used_once": sum(1 for v in c.values() if v == 1),
            "top100_share": round(100 * top100 / len(w), 1),
            "repeated_4grams_pct": round(100 * sum(n for n in grams.values() if n > 1) / max(1, sum(grams.values())), 1),
            "rare_words_present": sum(1 for r in RARE if r in c), "rare_words_listed": len(RARE),
            "top10": c.most_common(10)}, text


@torch.no_grad()
def ppl(model, blks):
    model.eval(); nll, n = 0.0, 0
    for i in range(0, len(blks), 16):
        x = torch.tensor(blks[i:i + 16])
        out = model(x, labels=x)
        k = x.numel() - x.shape[0]
        nll += out.loss.item() * k; n += k
    return round(math.exp(nll / n), 2)


def finetune(blks):
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", cache_dir=a.models)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train(); order = np.random.default_rng(0).permutation(len(blks))
    for i in range(0, len(order), BATCH):
        x = torch.tensor([blks[j] for j in order[i:i + BATCH]])
        loss = model(x, labels=x).loss
        loss.backward(); opt.step(); opt.zero_grad()
    model.eval()
    return model


@torch.no_grad()
def write_corpus(model, blks, seed):
    torch.manual_seed(seed); new = []
    tok.padding_side = "left"
    for i in range(0, len(blks), GEN_BATCH):
        prompts = [b[:PROMPT] for b in blks[i:i + GEN_BATCH]]
        x = torch.tensor(prompts)
        out = model.generate(x, attention_mask=torch.ones_like(x), do_sample=True, top_k=0, top_p=1.0,
                             temperature=1.0, max_new_tokens=BLOCK, min_new_tokens=BLOCK,
                             pad_token_id=tok.eos_token_id)
        new += [row[PROMPT:PROMPT + BLOCK].tolist() for row in out]
    return new


@torch.no_grad()
def sample(model):
    torch.manual_seed(1234)
    x = tok(OPENING, return_tensors="pt")["input_ids"]
    out = model.generate(x, attention_mask=torch.ones_like(x), do_sample=True, top_k=0, temperature=1.0,
                         max_new_tokens=60, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0])


res = {"tokens_per_corpus": len(blocks) * BLOCK, "blocks": len(blocks), "test_tokens": len(test_blocks) * BLOCK,
       "rare_list_size": len(RARE), "rare_examples": RARE[:40], "gens": []}
base = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", cache_dir=a.models)
res["gpt2_untuned_real_ppl"] = ppl(base, test_blocks); del base
print("untuned GPT-2 on real test: ppl", res["gpt2_untuned_real_ppl"], flush=True)
cur = blocks
for g in range(a.gens + 1):
    t0 = time.time()
    stats, text = corpus_stats(cur)
    open(os.path.join(a.out, "corpus_%d.txt" % g), "w", encoding="utf-8").write(text)
    model = finetune(cur)
    row = {"gen": g, "trained_on": "real Wikipedia" if g == 0 else "generation %d's writing" % (g - 1),
           "corpus": stats, "real_ppl": ppl(model, test_blocks), "own_ppl": ppl(model, cur), "sample": sample(model)}
    if g < a.gens:
        cur = write_corpus(model, cur, seed=g)
    row["secs"] = round(time.time() - t0)
    res["gens"].append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "corpus"}), "| distinct", stats["distinct"],
          "once", stats["used_once"], "rare", stats["rare_words_present"], "rep4", stats["repeated_4grams_pct"], flush=True)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    del model
