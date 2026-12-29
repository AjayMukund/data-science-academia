"""Ask a small chatbot to draw a raffle ticket, and read out its exact chance of naming each ticket.
Usage: python draws.py [out.json]   (Qwen2.5-0.5B-Instruct, Apache 2.0, CPU, one to three minutes)
A chatbot answers by giving every possible next word a chance and drawing from those chances, so reading the
chances out is the same experiment as asking it thousands of times, without the waiting."""
import collections, json, random, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
NAME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NAME); model = AutoModelForCausalLM.from_pretrained(NAME).eval()
END = tok.convert_tokens_to_ids("<|im_end|>")
from draws_prompts import PROMPTS
def ids(s): return tok(s, add_special_tokens=False).input_ids
def chat(msgs): return ids(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
@torch.no_grad()
def nxt(seq): return model(torch.tensor([seq])).logits[0, -1].softmax(-1)
DIG = {str(d): ids(str(d))[0] for d in range(10)}
def exact(pre, top):
    """P(reply is exactly n) for n = 1..top: digits are separate tokens, so multiply along the reply"""
    out = {}; p0 = nxt(pre)
    for a in "123456789":
        p1 = nxt(pre + [DIG[a]]); pa = float(p0[DIG[a]])
        if int(a) <= top: out[int(a)] = pa * float(p1[END])
        for b in "0123456789":
            n = int(a + b)
            if n > top: continue
            q = pa * float(p1[DIG[b]])
            if top == 100 and n == 10:
                p2 = nxt(pre + [DIG["1"], DIG["0"]]); out[100] = q * float(p2[DIG["0"]]); q *= float(p2[END])
            out[n] = q
    return dict(sorted(out.items()))
def draws(ex, n=1000, seed=0):
    r = random.Random(seed); k = list(ex); return dict(sorted(collections.Counter(r.choices(k, [ex[i] for i in k], k=n)).items()))
res = {}
for k, q in PROMPTS.items():
    top = 100 if k == "hundred" else 10
    ex = exact(chat([{"role": "user", "content": q}]), top)
    res[k] = {"prompt": q, "exact": ex, "draws_1000": draws(ex)}
    s = sum(ex.values())
    if top == 10: print(k, {a: round(p * 100, 1) for a, p in ex.items()}, "sum %.3f" % s, res[k]["draws_1000"])
    else:
        o = sorted(ex, key=ex.get, reverse=True); print(k, [(i, round(ex[i] * 100, 1)) for i in o[:12]], "sum %.3f" % s, "under 50: %.1f%%" % (100 * sum(p for i, p in ex.items() if i < 50)), "ends in 0: %.2f%%" % (100 * sum(p for i, p in ex.items() if i % 10 == 0)))
# ten draws in one chat: does it notice what it already said?
msgs = []; seq = []
for i in range(10):
    msgs.append({"role": "user", "content": PROMPTS["raffle"] if i == 0 else "Draw again at random. Reply with just the number."})
    ex = exact(chat(msgs), 10); a = max(ex, key=ex.get); seq.append((a, round(ex[a], 3))); msgs.append({"role": "assistant", "content": str(a)})
res["same_chat_top"] = seq; print("same chat, top pick each time", seq)
r = random.Random(2027); res["python_random_1000"] = dict(sorted(collections.Counter(r.randint(1, 10) for _ in range(1000)).items())); print("random.randint", res["python_random_1000"])
with torch.no_grad():
    c = [{"role": "user", "content": "Write one line of Python that draws a random raffle ticket from 1 to 10. Reply with only the code."}]
    x = torch.tensor([chat(c)]); o = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=50, do_sample=False, pad_token_id=END); res["code"] = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True); print("code:", res["code"])
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "draws.json", "w"), indent=1)
