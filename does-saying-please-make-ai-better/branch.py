"""The fork in the rose-bush question (id 83): each wording's own greedy answer opens "The number of thorns on each rose
bush is"; how likely is each candidate for the NEXT token there, under each wording? Writes out/branch.json.

    python branch.py --models <hf cache>
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("please_exp", os.path.join(HERE, "experiment.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)

ap = argparse.ArgumentParser(); ap.add_argument("--models", default=None)
ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct"); a = ap.parse_args()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()
q = next(x for x in json.load(open(os.path.join(E.BASE, "out", "questions.json"), encoding="utf-8")) if x["id"] == 83)
STEM = "The number of thorns on each rose bush is"
out = {"stem": STEM}
for w, tmpl in E.WORDINGS.items():
    ids = tok.apply_chat_template([{"role": "user", "content": tmpl % q["original"]}], add_generation_prompt=True,
                                  return_tensors="pt")
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=16, do_sample=False, output_scores=True, return_dict_in_generate=True)
    new = g.sequences[0, ids.shape[1]:]
    pieces = [tok.decode([int(t)]) for t in new]
    k = next(i for i in range(1, len(pieces)) if "".join(pieces[:i]).rstrip().endswith("rose bush is"))
    p = torch.softmax(g.scores[k][0], -1)
    top = torch.topk(p, 4)
    out[w] = {"opening": "".join(pieces[:k]), "chosen": pieces[k],
              "top": [(tok.decode([int(i)]), float(v)) for v, i in zip(top.values, top.indices)]}
    print(w, ascii(out[w]["chosen"]), [(ascii(t), round(v, 3)) for t, v in out[w]["top"]])
json.dump(out, open("out/branch.json", "w"), indent=1)
