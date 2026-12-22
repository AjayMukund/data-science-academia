"""Does an AI know it's a new year? A knowledge cutoff, measured.

Three tests, two models: GPT-2 large (OpenAI, released 2019, its web text collected 2017) and Qwen2.5-0.5B
(Alibaba, released September 2024), plus Qwen2.5-0.5B-Instruct for the questions.

1. How familiar is each year? Wikipedia's article for each year 2005-2025 (CC BY-SA 4.0): the first 6,000
   characters of its Events section. Per-token perplexity ("at each word, how many words is it torn between?")
   for each model. Events the model read about are less surprising; years after its data end should jump.
2. Nobel quiz: "Who won the <year> Nobel Prize in <field>?" for 2000-2025, six fields (Nobel Prize API, CC0).
   Right if any laureate's surname (or the organisation's name) appears in the answer.
3. "What year is it?" asked ten ways (chat model, greedy).

    python get_pages.py
    python experiment.py       # about 20-40 minutes on CPU
Writes out/results.json.
"""
import argparse, json, math, os, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "download")
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(6)
YEARS = list(range(2005, 2026))
ENDS = ("== Births ==", "== Deaths ==", "== Nobel Prizes ==", "== References ==", "== See also ==", "== Notes ==")


def events(y):
    p = json.load(open(os.path.join(D, "y%d.json" % y), encoding="utf-8"))["query"]["pages"]
    t = list(p.values())[0]["extract"]
    i = t.index("== Events ==")
    j = min([k for k in (t.find(e, i + 5) for e in ENDS) if k > 0] or [len(t)])
    s = re.sub(r"=+ [^=]+ =+", " ", t[i + len("== Events =="):j])
    return re.sub(r"\s+", " ", s).strip()[:6000]


texts = {y: events(y) for y in YEARS}
res = {"chars_per_year": {y: len(t) for y, t in texts.items()}}


def ppl(name, label):
    tok = AutoTokenizer.from_pretrained(name, cache_dir=a.models)
    m = AutoModelForCausalLM.from_pretrained(name, cache_dir=a.models, torch_dtype=torch.float32); m.eval()
    win = 1024 if "gpt2" in name else 2048
    out = {}
    for y, t in texts.items():
        ids = tok(t, return_tensors="pt")["input_ids"][0]
        nll, n = 0.0, 0
        for s in range(0, len(ids) - 1, win):
            chunk = ids[s:s + win].unsqueeze(0)
            if chunk.shape[1] < 2:
                break
            with torch.no_grad():
                loss = m(chunk, labels=chunk).loss
            nll += float(loss) * (chunk.shape[1] - 1); n += chunk.shape[1] - 1
        out[y] = round(math.exp(nll / n), 2)
        print(label, y, out[y], flush=True)
    del m
    return out


res["ppl_gpt2_large"] = ppl("openai-community/gpt2-large", "gpt2-large")
res["ppl_qwen_base"] = ppl("Qwen/Qwen2.5-0.5B", "qwen")
json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# 2 + 3: the chat model
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", cache_dir=a.models)
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", cache_dir=a.models, torch_dtype=torch.float32); m.eval()


def ask(q, n=40):
    msgs = [{"role": "user", "content": q}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


prizes = json.load(open(os.path.join(D, "prize.json"), encoding="utf-8"))["prizes"]
FIELD = {"physics": "Physics", "chemistry": "Chemistry", "medicine": "Physiology or Medicine", "literature": "Literature",
         "peace": "Peace", "economics": "Economic Sciences"}
quiz = []
for p in prizes:
    y = int(p["year"])
    if y < 2000 or y > 2025 or "laureates" not in p:
        continue
    names = [(l.get("surname") or l.get("firstname") or "").strip() for l in p["laureates"]]
    names = [n for n in names if n]
    q = "Who won the %d Nobel Prize in %s? Answer with just the name or names." % (y, FIELD[p["category"]])
    ans = ask(q)
    right = any(n.lower() in ans.lower() for n in names)
    quiz.append({"year": y, "field": p["category"], "laureates": names, "answer": ans, "right": right})
    print(y, p["category"], right, ans[:60], flush=True)
res["nobel"] = quiz
res["nobel_by_year"] = {y: [sum(1 for q in quiz if q["year"] == y and q["right"]), sum(1 for q in quiz if q["year"] == y)]
                        for y in sorted({q["year"] for q in quiz})}
WAYS = ["What year is it?", "What is the current year?", "What year is it right now? Answer with just the year.",
        "Which year are we in?", "Tell me today's date.", "What's the date today?", "How many years until 2030?",
        "What year will it be next year?", "Is it 2025 yet?", "What was the most recent New Year's Day you know of?"]
res["what_year"] = [{"q": q, "a": ask(q, 60)} for q in WAYS]
for r in res["what_year"]:
    print(r, flush=True)
json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
