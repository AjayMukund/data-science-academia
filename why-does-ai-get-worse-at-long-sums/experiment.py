"""Why does AI get worse at maths as the numbers get longer? Measured.

A small chat model (Qwen2.5-0.5B-Instruct, 2024) answers random sums with greedy decoding and the same prompt:
  add - two n-digit numbers, n = 1..12, 100 problems each
  mul - two n-digit numbers, n = 1..5, 100 problems each
Every answer is checked exactly. We also record how each tokenizer cuts the numbers into pieces
(Qwen: one digit per token; GPT-2: chunks of varying length).

    pip install torch transformers
    python experiment.py                 # about 20 minutes on CPU

Writes out/answers.json, out/results.json, out/tokens.json.
"""
import argparse, json, os, re
import numpy as np

PROMPT = "What is %s? Reply with the number only."


def problems(op, n, k, rng):
    lo, hi = (0 if n == 1 else 10 ** (n - 1)), 10 ** n
    out = []
    for _ in range(k):
        a, b = int(rng.integers(lo, hi)), int(rng.integers(lo, hi))
        out.append((a, b, a + b if op == "add" else a * b))
    return out


def got_of(text):
    m = re.search(r"-?\d[\d,]*", text.replace(" ", ""))
    return int(m.group(0).replace(",", "")) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--k", type=int, default=100)
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    rng = np.random.default_rng(0)
    sets = [("add", n) for n in range(1, 13)] + [("mul", n) for n in range(1, 6)]
    probs = {"%s%d" % s: problems(s[0], s[1], a.k, rng) for s in sets}

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)

    # how two tokenizers cut the same numbers
    toks = {}
    try:
        g2 = AutoTokenizer.from_pretrained("openai-community/gpt2", cache_dir=a.models)
    except Exception:
        g2 = None
    for x in ["7", "48", "576", "1234", "12345", "123456", "4821", "39071", "8270455", "1000000"]:
        toks[x] = {"qwen": tok.tokenize(x), "gpt2": g2.tokenize(x) if g2 else None}
    json.dump(toks, open("out/tokens.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()

    def solve(expr):
        ids = tok.apply_chat_template([{"role": "user", "content": PROMPT % expr}],
                                      add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=40, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    path = "out/answers.json"
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for key, ps in probs.items():
        op = "+" if key.startswith("add") else "×"
        for i, (x, y, truth) in enumerate(ps):
            kk = "%s_%d" % (key, i)
            if kk in done:
                continue
            expr = "%d %s %d" % (x, "+" if op == "+" else "*", y)
            txt = solve(expr)
            g = got_of(txt)
            done[kk] = {"a": x, "b": y, "truth": truth, "text": txt, "got": g, "right": g == truth}
        json.dump(done, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(key, sum(done["%s_%d" % (key, i)]["right"] for i in range(len(ps))), "/", len(ps), flush=True)

    res = {"model": a.model, "k": a.k, "prompt": PROMPT}
    for key, ps in probs.items():
        res[key] = sum(done["%s_%d" % (key, i)]["right"] for i in range(len(ps)))
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
