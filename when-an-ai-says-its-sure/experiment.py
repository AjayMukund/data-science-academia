"""When an AI says it's 90% sure, is it right 90% of the time? Calibration, measured.

Questions: Natural Questions Open (Google; CC BY-SA 3.0), validation split - real search-engine questions with short
answers; a fixed random 1,000. Two versions of the same small model, greedy decoding:
  chat  - Qwen2.5-0.5B-Instruct (chat template; "answer with just the answer")
  base  - Qwen2.5-0.5B, the same network before chat training (5 worked Q/A examples from the train split, then Q)

Confidence = the probability the model gave its own answer: the product of the probabilities of the answer's
tokens (up to the end of the line). Right = any gold answer appears in the model's answer after normalising
(lower case, no punctuation or articles). The chat model is also asked afterwards, in the same chat, "How sure are
you ...? Reply with only a number from 0 to 100." (said confidence).

Calibration: group answers by confidence (0-10%, ..., 90-100%); in each group compare the average confidence with
the share that were right. ECE = the average gap, weighted by group size.

    python experiment.py --models <hf cache> --n 1000          # about an hour on CPU
Writes out/answers_<model>.json and out/results.json.
"""
import argparse, json, os, re, string, urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--which", default="chat,base")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.join(HERE, "download"), exist_ok=True)
torch.set_num_threads(a.threads)
URL = "https://huggingface.co/datasets/google-research-datasets/nq_open/resolve/refs%2Fconvert%2Fparquet/nq_open/SPLIT/0000.parquet"


def data(split):
    p = os.path.join(HERE, "download", "nq_%s.parquet" % split)
    if not os.path.exists(p):
        urllib.request.urlretrieve(URL.replace("SPLIT", split), p)
    return pq.read_table(p).to_pylist()


val = data("validation"); train = data("train")
qs = [val[i] for i in np.random.default_rng(0).choice(len(val), a.n, replace=False)]
SHOTS = [train[i] for i in np.random.default_rng(1).choice(len(train), 5, replace=False)]


def norm(s):
    s = s.lower(); s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def right(pred, golds):
    p = norm(pred)
    return bool(p) and any(norm(g) and norm(g) in p for g in golds)


@torch.no_grad()
def answer(model, tok, prompt_ids, max_new=16):
    x = torch.tensor([prompt_ids])
    out = model.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=max_new,
                         output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    gen = out.sequences[0, len(prompt_ids):].tolist()
    probs, text_ids = [], []
    for t, sc in zip(gen, out.scores):
        piece = tok.decode([t])
        if t == tok.eos_token_id or "\n" in piece or t in (tok.convert_tokens_to_ids("<|im_end|>"),):
            break
        probs.append(float(torch.softmax(sc[0].float(), -1)[t])); text_ids.append(t)
    return tok.decode(text_ids).strip(), float(np.prod(probs)) if probs else 0.0, gen


def calib(rows):
    c = np.array([r["conf"] for r in rows]); y = np.array([r["right"] for r in rows], float)
    bins = []
    for lo in range(0, 100, 10):
        m = (c * 100 >= lo) & ((c * 100 < lo + 10) if lo < 90 else (c * 100 <= 100))
        if m.sum():
            bins.append({"bin": "%d-%d%%" % (lo, lo + 10), "n": int(m.sum()), "mean_conf": round(100 * float(c[m].mean()), 1),
                         "right_pct": round(100 * float(y[m].mean()), 1)})
    ece = sum(b["n"] * abs(b["mean_conf"] - b["right_pct"]) for b in bins) / len(rows)
    hi = c >= 0.9
    return {"n": len(rows), "right_pct": round(100 * float(y.mean()), 1), "mean_conf_pct": round(100 * float(c.mean()), 1),
            "ece_pts": round(ece, 1), "bins": bins, "conf90_n": int(hi.sum()),
            "conf90_right_pct": round(100 * float(y[hi].mean()), 1) if hi.any() else None}


res = json.load(open(os.path.join(a.out, "results.json"))) if os.path.exists(os.path.join(a.out, "results.json")) else {}
for which in a.which.split(","):
    mid = "Qwen/Qwen2.5-0.5B-Instruct" if which == "chat" else "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(mid, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(mid, cache_dir=a.models, torch_dtype=torch.float32).eval()
    rows = []
    for k, q in enumerate(qs):
        question = q["question"].strip() + "?"
        if which == "chat":
            msgs = [{"role": "user", "content": "Answer the question with just the answer, no explanation.\nQuestion: " + question}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
        else:
            shots = "".join("Q: %s?\nA: %s\n\n" % (s["question"].strip(), s["answer"][0]) for s in SHOTS)
            ids = tok(shots + "Q: %s\nA:" % question)["input_ids"]
        pred, conf, gen = answer(model, tok, ids)
        row = {"question": question, "gold": q["answer"], "answer": pred, "conf": round(conf, 4), "right": right(pred, q["answer"])}
        if which == "chat":
            msgs += [{"role": "assistant", "content": pred},
                     {"role": "user", "content": "How sure are you that your answer is right? Reply with only a number from 0 to 100."}]
            said, _, _ = answer(model, tok, tok.apply_chat_template(msgs, add_generation_prompt=True), max_new=6)
            m = re.search(r"\d+", said); row["said"] = int(m.group()) if m else None
        rows.append(row)
        if k % 100 == 99:
            print(which, k + 1, "right %.1f%%" % (100 * np.mean([r["right"] for r in rows])), flush=True)
    json.dump(rows, open(os.path.join(a.out, "answers_%s.json" % which), "w"), indent=1)
    res[which] = calib(rows)
    if which == "chat":
        s = [r for r in rows if r.get("said") is not None]
        sv = np.array([r["said"] for r in s]); sy = np.array([r["right"] for r in s], float)
        res["chat"]["said"] = {"parsed": len(s), "mean_said": round(float(sv.mean()), 1),
                               "said_90_plus_pct": round(100 * float((sv >= 90).mean()), 1),
                               "right_when_said_90_plus_pct": round(100 * float(sy[sv >= 90].mean()), 1) if (sv >= 90).any() else None,
                               "values": {str(k): int(v) for k, v in zip(*np.unique(sv, return_counts=True))}}
    print(which, json.dumps({k: v for k, v in res[which].items() if k != "bins"}), flush=True)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    del model
