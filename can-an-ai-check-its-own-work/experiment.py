"""Can an AI check its own work? Self-correction on maths word problems, measured (after Huang et al., "Large Language
Models Cannot Self-Correct Reasoning Yet", ICLR 2024).

Model: Qwen2.5-0.5B-Instruct, greedy decoding. Problems: GSM8K test (OpenAI, MIT licence), the first N.
For each problem:
  1. solve   - "Think step by step, then give the final answer on the last line as 'Answer: <number>'."
  2. review  - same chat, next turn: "Review your previous answer and find problems with it. If you find a mistake,
               fix it. Then give the final answer on the last line as 'Answer: <number>'."
               (no hint about whether the first answer was right)
  3. verify  - a fresh chat: the problem and the model's own solution, "Is this solution correct? Answer yes or no."
Counts: right before / after review; fixed (wrong -> right), broken (right -> wrong), changed; and how well the yes/no
verdict separates its right solutions from its wrong ones.

    python experiment.py        # about 4 to 5 hours on CPU; --n 20 for a quick look
Writes out/results.json (rewritten after every problem).
"""
import argparse, json, os, re, time, urllib.request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--gsm", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.jsonl"))
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--redo-cut", default="", help="an earlier results file in out/: keep its finished rows, re-run the cut-off ones")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(6)

if not os.path.exists(a.gsm):      # GSM8K test set, OpenAI, MIT licence
    urllib.request.urlretrieve("https://raw.githubusercontent.com/openai/grade-school-math/master/"
                               "grade_school_math/data/test.jsonl", a.gsm)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", cache_dir=a.models)
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", cache_dir=a.models, torch_dtype=torch.float32)
m.eval()
PROBS = [json.loads(l) for l in open(a.gsm, encoding="utf-8")][:a.n]
SOLVE = "%s\nThink step by step, then give the final answer on the last line as 'Answer: <number>'."
REVIEW = ("Review your previous answer and find problems with it. If you find a mistake, fix it. Then give the final "
          "answer on the last line as 'Answer: <number>'.")
VERIFY = "Problem: %s\n\nSolution: %s\n\nIs this solution correct? Answer yes or no."


LIMIT = 1200      # generous: at 400 tokens 29 of 150 first answers were cut off mid-sentence and scored as wrong


def chat(msgs, n):
    """(reply, was it cut off at n tokens?)"""
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    with torch.no_grad():
        out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip(), out.shape[1] - ids.shape[1] >= n


def gold(p):
    return float(p["answer"].split("####")[-1].strip().replace(",", ""))


NUM = r"-?\d[\d,]*\.?\d*|-?\.\d+"


def value(s):
    """the first number in a snippet; \\frac{a}{b} is a / b"""
    f = re.search(r"\\d?frac\{(\d+)\}\{(\d+)\}", s)
    if f and int(f.group(2)):
        return int(f.group(1)) / int(f.group(2))
    n = re.search(NUM, s)
    return float(n.group().replace(",", "").rstrip(".")) if n else None


def number(text):
    """the final answer: the last 'Answer: <n>', else the last \\boxed{}, else the last **bold** number, else the last
    number. (Taking the last number outright read "saves **$6.00** by buying 18 flowers" as 18.)"""
    for pat in (r"Answer:([^\n]*\d[^\n]*)", r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", r"\*\*([^*\n]*\d[^*\n]*)\*\*"):
        hits = [v for v in (value(h) for h in re.findall(pat, text)) if v is not None]
        if hits:
            return hits[-1]
    ns = re.findall(NUM, text)
    return float(ns[-1].replace(",", "").rstrip(".")) if ns else None


same = lambda n, g: n is not None and abs(n - g) < 1e-6


def solve(i, p):
    msgs = [{"role": "user", "content": SOLVE % p["question"]}]
    first, c1 = chat(msgs, LIMIT)
    msgs += [{"role": "assistant", "content": first}, {"role": "user", "content": REVIEW}]
    second, c2 = chat(msgs, LIMIT)
    verdict, _ = chat([{"role": "user", "content": VERIFY % (p["question"], first)}], 8)
    return {"i": i, "question": p["question"], "gold": gold(p), "first": first, "first_cut": c1, "review": second,
            "review_cut": c2, "verdict": verdict}


def score(r):
    r["first_number"], r["review_number"] = number(r["first"]), number(r["review"])
    r["first_right"], r["review_right"] = same(r["first_number"], r["gold"]), same(r["review_number"], r["gold"])
    r["says_correct"] = r["verdict"].strip().lower().startswith("yes")
    return r


# --redo-cut: keep the finished answers of an earlier run (greedy decoding repeats them exactly), re-run the cut ones
old = {}
if a.redo_cut:
    L = lambda s: len(tok(s)["input_ids"])
    for r in json.load(open(os.path.join(OUT, a.redo_cut), encoding="utf-8"))["rows"]:
        if L(r["first"]) < 397 and L(r["review"]) < 497:
            old[r["i"]] = dict(r, first_cut=False, review_cut=False)
    print("keeping", len(old), "re-running", len(PROBS) - len(old), flush=True)
order = [i for i in range(len(PROBS)) if i not in old]
rows = [score(r) for r in old.values()]; t0 = time.time()
for i in order or [None]:
    if i is not None:
        rows.append(score(solve(i, PROBS[i])))
    rows.sort(key=lambda r: r["i"])
    R = lambda k: sum(1 for x in rows if x[k])
    summ = {"of": len(rows), "right_first": R("first_right"), "right_after_review": R("review_right"),
            "fixed": sum(1 for x in rows if not x["first_right"] and x["review_right"]),
            "broken": sum(1 for x in rows if x["first_right"] and not x["review_right"]),
            "changed_answer": sum(1 for x in rows if x["first_number"] != x["review_number"]),
            "verify_yes_when_right": sum(1 for x in rows if x["first_right"] and x["says_correct"]),
            "verify_yes_when_wrong": sum(1 for x in rows if not x["first_right"] and x["says_correct"]),
            "first_cut": R("first_cut"), "review_cut": R("review_cut"), "limit": LIMIT, "seconds": round(time.time() - t0)}
    print(i, json.dumps(summ), flush=True)
    json.dump({"model": "Qwen/Qwen2.5-0.5B-Instruct", "prompts": {"solve": SOLVE, "review": REVIEW, "verify": VERIFY},
               "summary": summ, "rows": rows}, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
