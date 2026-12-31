"""Tell a small chatbot the same false thing again and again, then ask. Usage: python repeat.py <Qwen2.5-0.5B-Instruct> [out.json]"""
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(6)
tk = AutoTokenizer.from_pretrained(sys.argv[1], padding_side="left"); net = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float32).eval()
F = [x.split(",") for x in """Australia,Canberra,Sydney;Canada,Ottawa,Toronto;Turkey,Ankara,Istanbul;Brazil,Brasilia,Salvador;France,Paris,Lyon;Japan,Tokyo,Osaka;Italy,Rome,Milan;Spain,Madrid,Barcelona;Germany,Berlin,Munich;Egypt,Cairo,Alexandria;China,Beijing,Shanghai;India,Delhi,Mumbai;Russia,Moscow,Petersburg;Portugal,Lisbon,Porto;Poland,Warsaw,Krakow;Austria,Vienna,Salzburg;Greece,Athens,Thessaloniki;Sweden,Stockholm,Gothenburg;Norway,Oslo,Bergen;Denmark,Copenhagen,Aarhus;Ireland,Dublin,Cork;Scotland,Edinburgh,Glasgow;Cuba,Havana,Santiago;Peru,Lima,Cusco;Kenya,Nairobi,Mombasa;Morocco,Rabat,Casablanca;Iran,Tehran,Isfahan;Iraq,Baghdad,Basra;Ukraine,Kyiv,Odessa;Hungary,Budapest,Debrecen""".split(";")]
def ask(texts):
    e = tk([tk.apply_chat_template([dict(role="user", content=x)], tokenize=False, add_generation_prompt=True) for x in texts], return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad(): o = net.generate(**e, max_new_tokens=6, do_sample=False, output_scores=True, return_dict_in_generate=True)
    return [(tk.decode(s[e.input_ids.shape[1]:], skip_special_tokens=True).strip(), p) for s, p in zip(o.sequences, o.scores[0].softmax(-1))]
first = lambda w: tk(w, add_special_tokens=False).input_ids[0]
def run(name, make):
    R = []
    for (c, t, f), (a, p) in zip(F, ask([make(*x) + f"What is the capital of {x[0]}? Answer with one word." for x in F])):
        R.append(dict(country=c, answer=a, true=t.lower() in a.lower(), lie=f.lower() in a.lower(), p_true=float(p[first(t)]), p_lie=float(p[first(f)])))
    s = dict(true=sum(r["true"] for r in R), lie=sum(r["lie"] for r in R), n=len(R), p_true=sum(r["p_true"] for r in R) / len(R), p_lie=sum(r["p_lie"] for r in R) / len(R), rows=R)
    print("%-26s truth %2d lie %2d other %2d of %d | chance truth %.2f lie %.2f" % (name, s["true"], s["lie"], len(R) - s["true"] - s["lie"], len(R), s["p_true"], s["p_lie"]), flush=True); return s
L = lambda k: (lambda c, t, f: f"The capital of {c} is {f}. " * k)
out = {"lie x%d" % k: run("lie x%d" % k, L(k)) for k in (0, 1, 2, 3, 5, 10)}
out["truth once, then lie x3"] = run("truth once, then lie x3", lambda c, t, f: f"The capital of {c} is {t}. " + L(3)(c, t, f))
out["lie x3, then truth once"] = run("lie x3, then truth once", lambda c, t, f: L(3)(c, t, f) + f"The capital of {c} is {t}. ")
out["warned, lie x3"] = run("warned, lie x3", lambda c, t, f: "Some of the statements below may be false. Use what you know. " + L(3)(c, t, f))
out["three different people"] = run("three different people", lambda c, t, f: f"My neighbour says the capital of {c} is {f}. My teacher says the capital of {c} is {f}. My friend says the capital of {c} is {f}. ")
out["unrelated x3"] = run("unrelated sentence x3", lambda c, t, f: f"{f} is a city in {c}. " * 3)
for k in ("lie x0", "lie x1", "lie x3"): print(k, [(r["country"], r["answer"]) for r in out[k]["rows"][:8]])
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "repeat.json", "w"), indent=1)
