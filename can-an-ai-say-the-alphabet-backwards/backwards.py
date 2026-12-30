"""Can a small chatbot go backwards through a list it knows forwards?
Usage: python backwards.py [model] [out.json]   (default Qwen/Qwen2.5-0.5B-Instruct, CPU; most likely answer each time)"""
import json, re, string, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B-Instruct"; OUT = sys.argv[2] if len(sys.argv) > 2 else "backwards.json"
tok = AutoTokenizer.from_pretrained(NAME, padding_side="left"); model = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).eval(); res = {"model": NAME}; t0 = time.time()
@torch.no_grad()
def ask(qs, new=8, bs=13):
    out = []
    for i in range(0, len(qs), bs):
        x = tok([tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q in qs[i:i + bs]], return_tensors="pt", padding=True, add_special_tokens=False)
        o = model.generate(**x, max_new_tokens=new, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id); out += tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return [s.strip() for s in out]
L = list(string.ascii_uppercase); DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(); MON = "January February March April May June July August September October November December".split(); NUM = [str(n) for n in range(1, 27)]
def run(name, seq, q, step, last=False, new=8):
    """every item that has a neighbour on that side; right = the first (or last) item of the list named in the reply"""
    pairs = [(seq[i], seq[i + step]) for i in range(len(seq)) if 0 <= i + step < len(seq)]; rep = ask([q.format(x=a) for a, _ in pairs], new); rows = []
    pat = r"\b(%s)\b" % "|".join(sorted(seq, key=len, reverse=True))
    for (a, b), r in zip(pairs, rep):
        f = re.findall(pat, r); g = (f[-1] if last else f[0]) if f else None; rows.append([a, b, g, r])
    k = sum(g == b for _, b, g, _ in rows); res[name] = {"right": k, "of": len(rows), "rows": rows}; print("%-26s %2d of %2d  %s" % (name, k, len(rows), " ".join("%s>%s" % (a, g) for a, b, g, _ in rows if g != b)[:150]), "%.0fs" % (time.time() - t0), flush=True)
for w, s in (("after", 1), ("before", -1)):
    run("letter_" + w, L, "Which letter comes right %s {x} in the alphabet? Reply with just the letter." % w, s)
    run("letter_%s_reworded" % w, L, "In the alphabet, what is the letter immediately %s {x}? Answer with one letter only." % w, s)
    run("day_" + w, DAYS, "Which day comes right %s {x}? Reply with just the day." % w, s)
    run("month_" + w, MON, "Which month comes right %s {x}? Reply with just the month." % w, s)
    run("number_" + w, NUM, "Which number comes right %s {x}? Reply with just the number." % w, s)
run("before_alphabet_given", L, "The alphabet: " + " ".join(L) + ". Which letter comes right before {x} in the alphabet? Reply with just the letter.", -1)
run("before_reversed_given", L, "The alphabet backwards: " + " ".join(L[::-1]) + ". In this list, which letter comes right after {x}? Reply with just the letter.", -1)
run("before_say_it_first", L, "Which letter comes right before {x} in the alphabet? First write the alphabet from A up to {x}. Then, on a new line, write 'Answer:' and the letter.", -1, True, 90)
for n, q in (("forwards", "Say the alphabet, from A to Z. Reply with just the letters."), ("backwards", "Say the alphabet backwards, from Z to A. Reply with just the letters.")):
    r = ask([q], 110)[0]; g = re.findall(r"[A-Z]", r.upper()); w = L if n == "forwards" else L[::-1]; k = next((i for i in range(26) if i >= len(g) or g[i] != w[i]), 26); res[n] = {"reply": r, "right_from_start": k}; print(n, k, repr(r[:200]))
# the bare habit, no question asked: after "K," how likely is the next letter, and the one before?
@torch.no_grad()
def pr(ctx): return model(tok(ctx, return_tensors="pt", add_special_tokens=False).input_ids).logits[0, -1].softmax(-1)
one = {c: tok(" " + c, add_special_tokens=False).input_ids[0] for c in L}; fw, bw = [], []
for i in range(1, 25): p = pr(" %s," % L[i]); fw.append(float(p[one[L[i + 1]]])); bw.append(float(p[one[L[i - 1]]]))
res["bare"] = {"next": fw, "previous": bw}; print("bare ' K,': next %.3f, previous %.3f (mean chance)" % (sum(fw) / 24, sum(bw) / 24), "%.0fs" % (time.time() - t0))
json.dump(res, open(OUT, "w"), indent=1)
