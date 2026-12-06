"""Memory probe: shown the first half of a GSM8K test question, does a model continue it word for word?

For each of the 100 questions in out/questions.json: the first half of the words as a prompt, greedy decoding,
and we count how many of the next 12 words come out exactly as published (stopping at the first miss).
Two models: Qwen2.5-0.5B (base, 2024) and GPT-2 large (2019 - two years before GSM8K was published, so it cannot
have seen it: the control). Two question sets: as published, and our changed-numbers version (seen by nobody).

    python probe.py --models hf       # a few minutes on CPU
Writes out/probe.json.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--k", type=int, default=12)
a = ap.parse_args()
qs = json.load(open("out/questions.json", encoding="utf-8"))
torch.set_num_threads(os.cpu_count())


def run(name):
    try:
        tok = AutoTokenizer.from_pretrained(name, cache_dir=a.models)
        m = AutoModelForCausalLM.from_pretrained(name, cache_dir=a.models, torch_dtype=torch.float32).eval()
    except OSError:
        if "gpt2-large" not in name:
            raise
        # A cache holding only gpt2-large's weights: same tokenizer as gpt2, published shape 36 x 1280 x 20.
        from huggingface_hub import snapshot_download
        from transformers import GPT2Config, GPT2LMHeadModel
        tok = AutoTokenizer.from_pretrained("openai-community/gpt2", cache_dir=a.models)
        d = snapshot_download(name, cache_dir=a.models, local_files_only=True)
        m = GPT2LMHeadModel.from_pretrained(d, config=GPT2Config(n_embd=1280, n_layer=36, n_head=20),
                                            torch_dtype=torch.float32).eval()
    out = {}
    for kind in ("original", "numbers"):
        rows = []
        for q in qs:
            words = q[kind].split()
            cut = len(words) // 2
            prompt, rest = " ".join(words[:cut]), words[cut:cut + a.k]
            ids = tok(prompt, return_tensors="pt").input_ids
            with torch.no_grad():
                g = m.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
            got = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).split()
            n = 0
            for x, y in zip(got, rest):
                if x != y:
                    break
                n += 1
            rows.append({"id": q["id"], "matched": n, "of": len(rest), "got": " ".join(got[:a.k]), "truth": " ".join(rest)})
        out[kind] = {"rows": rows, "mean_words": sum(r["matched"] for r in rows) / len(rows),
                     "full_match": sum(r["matched"] == r["of"] for r in rows),
                     "five_plus": sum(r["matched"] >= 5 for r in rows)}
        print(name, kind, out[kind]["mean_words"], out[kind]["full_match"], out[kind]["five_plus"], flush=True)
    return out


res = {n: run(n) for n in ("Qwen/Qwen2.5-0.5B", "openai-community/gpt2-large")}
json.dump(res, open("out/probe.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
