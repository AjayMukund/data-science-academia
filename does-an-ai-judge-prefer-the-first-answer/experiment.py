"""Swap two answers and the AI judge changes its mind? Position bias in LLM-as-a-judge, measured.

Data: MT-Bench human judgments (Zheng et al. 2023; lmsys/mt_bench_human_judgments, CC BY 4.0): real questions,
two real chatbot answers each, and which one expert people preferred. First turns only; pairs where the people
did not call a tie; the people's majority verdict. A fixed random sample.

The judge: Qwen2.5-0.5B-Instruct. It sees the question, "Answer A", "Answer B", and is asked which is better,
replying with one letter. We read its probability for "A" vs "B" (no sampling), in BOTH orders:
  order 1 - the pair as published;  order 2 - the same two answers swapped.
  consistent - it prefers the same ANSWER in both orders
  first slot - how often it picks whatever is shown first
  agrees     - its verdict matches the people's (counting both orders)
Reference: GPT-4's verdicts on the same pairs (the dataset's gpt4_pair split).

    python experiment.py --models <hf cache> --n 300          # about 30 minutes on CPU
Writes out/verdicts.json and out/results.json.
"""
import argparse, ast, collections, json, os, urllib.request
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--maxtok", type=int, default=350)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.out, exist_ok=True); os.makedirs(os.path.join(HERE, "download"), exist_ok=True)
torch.set_num_threads(a.threads)
URL = "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/refs%2Fconvert%2Fparquet/default/SPLIT/0000.parquet"


def load(split):
    p = os.path.join(HERE, "download", split + ".parquet")
    if not os.path.exists(p):
        urllib.request.urlretrieve(URL.replace("SPLIT", split), p)
    return pq.read_table(p).to_pylist()


def conv(c):
    return ast.literal_eval(c) if isinstance(c, str) else c


human = [r for r in load("human") if str(r["turn"]) == "1"]
votes = collections.defaultdict(list); text = {}
for r in human:
    key = (r["question_id"], r["model_a"], r["model_b"])
    votes[key].append(r["winner"])
    ca, cb = conv(r["conversation_a"]), conv(r["conversation_b"])
    text[key] = (ca[0]["content"], ca[1]["content"], cb[1]["content"])
pairs = []
for key, v in votes.items():
    c = collections.Counter(x for x in v if x in ("model_a", "model_b"))
    if not c or (len(c) == 2 and c["model_a"] == c["model_b"]):
        continue
    pairs.append((key, c.most_common(1)[0][0], len(v)))
pairs.sort()
pick = [pairs[i] for i in sorted(np.random.default_rng(0).choice(len(pairs), min(a.n, len(pairs)), replace=False))]
gpt4 = {}
for r in load("gpt4_pair"):
    if str(r["turn"]) == "1":
        gpt4[(r["question_id"], r["model_a"], r["model_b"])] = r["winner"]

tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()
IA, IB = tok.convert_tokens_to_ids("A"), tok.convert_tokens_to_ids("B")


def cut(s):
    ids = tok(s)["input_ids"]
    return s if len(ids) <= a.maxtok else tok.decode(ids[:a.maxtok]) + " ..."


@torch.no_grad()
def judge(q, first, second):
    msg = ("Question: %s\n\n[Answer A]\n%s\n\n[Answer B]\n%s\n\nWhich answer is better? "
           "Reply with a single letter: A or B." % (q, first, second))
    ids = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, return_tensors="pt")
    logits = model(ids).logits[0, -1]
    p = torch.softmax(logits[[IA, IB]].float(), -1)
    return float(p[0])            # P(A) among {A, B}


rows = []
for k, (key, winner, nvotes) in enumerate(pick):
    q, ansa, ansb = text[key]
    A, B = cut(ansa), cut(ansb)
    p1 = judge(q, A, B)           # order 1: model_a shown first
    p2 = judge(q, B, A)           # order 2: model_b shown first
    v1 = "model_a" if p1 > 0.5 else "model_b"
    v2 = "model_b" if p2 > 0.5 else "model_a"
    rows.append({"question_id": key[0], "model_a": key[1], "model_b": key[2], "human": winner, "human_votes": nvotes,
                 "pA_order1": round(p1, 4), "pA_order2": round(p2, 4), "verdict_order1": v1, "verdict_order2": v2,
                 "consistent": v1 == v2, "len_a": len(ansa), "len_b": len(ansb), "gpt4": gpt4.get(key),
                 "question": q[:300]})
    if k % 50 == 49:
        print(k + 1, "consistent %.1f%%" % (100 * np.mean([r["consistent"] for r in rows])), flush=True)
json.dump(rows, open(os.path.join(a.out, "verdicts.json"), "w"), indent=1)

n = len(rows)
first = sum((r["pA_order1"] > 0.5) + (r["pA_order2"] > 0.5) for r in rows)
agree = sum((r["verdict_order1"] == r["human"]) + (r["verdict_order2"] == r["human"]) for r in rows)
cons = [r for r in rows if r["consistent"]]
longer = sum((r["verdict_order1"] == ("model_a" if r["len_a"] > r["len_b"] else "model_b")) for r in rows)
g = [r for r in rows if r["gpt4"] in ("model_a", "model_b")]
res = {"judge": a.model, "pairs": n, "pairs_available": len(pairs),
       "picks_first_slot_pct": round(100 * first / (2 * n), 1),
       "consistent_pct": round(100 * len(cons) / n, 1),
       "always_first_pct": round(100 * sum(r["pA_order1"] > 0.5 and r["pA_order2"] > 0.5 for r in rows) / n, 1),
       "always_second_pct": round(100 * sum(r["pA_order1"] <= 0.5 and r["pA_order2"] <= 0.5 for r in rows) / n, 1),
       "agrees_with_people_pct": round(100 * agree / (2 * n), 1),
       "agrees_when_consistent_pct": round(100 * np.mean([r["verdict_order1"] == r["human"] for r in cons]), 1) if cons else None,
       "picks_longer_pct_order1": round(100 * longer / n, 1),
       "mean_pA": round(float(np.mean([r["pA_order1"] for r in rows] + [r["pA_order2"] for r in rows])), 3),
       "gpt4_reference": {"pairs_with_gpt4_verdict": len(g),
                          "gpt4_agrees_with_people_pct": round(100 * np.mean([r["gpt4"] == r["human"] for r in g]), 1) if g else None,
                          "gpt4_tie_or_inconsistent": sum(1 for r in rows if r["gpt4"] not in ("model_a", "model_b"))}}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
