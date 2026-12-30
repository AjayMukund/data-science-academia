"""Follow-ups to backwards.py: the bare habit for letters against numbers, what the wrong answers are, and the code fix.
Usage: python why.py   (needs backwards.json; Qwen2.5-0.5B-Instruct, CPU, under a minute)"""
import json, re, string, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); N = "Qwen/Qwen2.5-0.5B-Instruct"; tok = AutoTokenizer.from_pretrained(N); model = AutoModelForCausalLM.from_pretrained(N, torch_dtype=torch.float32).eval(); L = string.ascii_uppercase; R = json.load(open("backwards.json")); out = {}
for k in ("letter_before", "letter_before_reworded"):
    w = [(a, g) for a, b, g, _ in R[k]["rows"] if g != b]; n = sum(g and L.index(g) == L.index(a) + 1 for a, g in w); out[k] = [len(w), n]; print(k, "wrong", len(w), "of which the letter AFTER instead", n)
print("say-it-first replies", [r[3][:90] for r in R["before_say_it_first"]["rows"][3:9:2]])
ids = lambda s: tok(s, add_special_tokens=False).input_ids
@torch.no_grad()
def logp(ctx, cont):
    c, x = ids(ctx), ids(ctx + cont); assert x[:len(c)] == c; p = model(torch.tensor([x])).logits[0].log_softmax(-1); return float(sum(p[i - 1, x[i]] for i in range(len(c), len(x))).exp())
def habit(seq, name):
    """a run of three already going up (or down): how likely is the right next one?"""
    up = [logp(", ".join(seq[i:i + 3]) + ",", " " + seq[i + 3]) for i in range(len(seq) - 3)]; r = seq[::-1]; dn = [logp(", ".join(r[i:i + 3]) + ",", " " + r[i + 3]) for i in range(len(r) - 3)]
    out[name] = [sum(up) / len(up), sum(dn) / len(dn)]; print(name, "going up %.3f, going down %.3f" % tuple(out[name]))
habit(list(L), "letters"); habit([str(i) for i in range(1, 27)], "numbers")
for q in ("Write one line of Python that prints the alphabet backwards, from Z to A. Reply with only the code.", "Write Python code that prints the letter right before K in the alphabet. Reply with only the code."):
    x = torch.tensor([ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))])
    with torch.no_grad(): o = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=70, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    out[q] = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True); print(q[:60], "->", repr(out[q]))
json.dump(out, open("why.json", "w"), indent=1)
