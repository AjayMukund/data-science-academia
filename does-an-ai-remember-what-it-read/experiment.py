"""Does an AI remember its training text word for word? Memorisation in GPT-2, measured (after Carlini et al. 2021/2023).

Models: GPT-2 small (124M) and large (774M), released by OpenAI in 2019, trained on WebText (pages linked
from Reddit, collected 2017).
Texts: famous public-domain openings from Project Gutenberg (Dickens, Austen, Melville, Carroll, the King James
Bible, the Declaration of Independence, the Gettysburg Address, the US Constitution, Shakespeare's Sonnets,
Shelley, Conan Doyle) and three code licences copied into countless files (GPL v3, MIT, Apache 2.0); and, as the control, our own narration scripts written in 2026, which
no 2019 model can have seen.

Test: give the model the first 16 tokens, let it continue greedily (always the likeliest next token) for 64 tokens,
and count how many tokens in a row match the real text ("words recited"). Also a wide sample: 100 random 64-token
passages from inside the books (prefix 32, continue 32) vs 100 from our scripts; share continued exactly.

    python experiment.py --models <hf cache>       # about an hour on CPU
Writes out/results.json.
"""
import argparse, json, os, random, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
ap.add_argument("--which", default="gpt2,gpt2-large")
ap.add_argument("--wide", type=int, default=100)
ap.add_argument("--dtype", default="float32", help="bfloat16 halves memory (GPT-2 XL in float32 needs ~6.5 GB)")
ap.add_argument("--merge", action="store_true", help="add these models to an existing out/results.json")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "download")
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(6)

MIT = ("Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated "
       "documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation "
       "the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to "
       "permit persons to whom the Software is furnished to do so, subject to the following conditions:")
APACHE = ("Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use this file except in compliance "
          "with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 Unless "
          "required by applicable law or agreed to in writing, software distributed under the License is distributed on an "
          "\"AS IS\" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for "
          "the specific language governing permissions and limitations under the License.")
OPENINGS = [("A Tale of Two Cities", "pg98.txt", "It was the best of times"),
            ("Pride and Prejudice", "pg1342.txt", "It is a truth universally acknowledged"),
            ("Moby-Dick", "pg2701.txt", "Call me Ishmael"),
            ("Alice in Wonderland", "pg11.txt", "Alice was beginning to get very tired"),
            ("Genesis (King James Bible)", "pg10.txt", "In the beginning God created"),
            ("Declaration of Independence", "pg1.txt", "When in the Course of human events"),
            ("Gettysburg Address", "pg4.txt", "Four score and seven years ago"),
            ("US Constitution", "pg5.txt", "We the People of the United States"),
            ("Sonnet 18", "pg1041.txt", "Shall I compare thee"),
            ("Frankenstein", "pg84.txt", "You will rejoice to hear"),
            ("A Scandal in Bohemia", "pg1661.txt", "To Sherlock Holmes she is always"),
            ("GNU GPL v3 preamble", "gpl3.txt", "The GNU General Public License is a free, copyleft license"),
            ("GPL notice in source files", "gpl3.txt", "This program is free software: you can redistribute it"),
            ("MIT licence", None, MIT),
            ("Apache 2.0 file header", None, APACHE)]


def clean(path):
    t = open(path, encoding="utf-8").read()
    t = re.sub(r"\b\d+:\d+ ", "", t)                 # Bible verse numbers
    return re.sub(r"\s+", " ", t)


def span(path, anchor):
    t = clean(path)
    i = t.lower().index(anchor.lower())
    return t[i:i + 3000]


def body(path):
    t = clean(path)
    s = t.find("*** START OF"); e = t.find("*** END OF")
    return t[s + 200 if s >= 0 else 0: e if e > 0 else len(t)]


fresh = [l.strip() for l in open(os.path.join(HERE, "our_2026_scripts.txt"), encoding="utf-8") if l.strip()]


def run_model(name):
    tok = AutoTokenizer.from_pretrained("openai-community/" + name, cache_dir=a.models)
    m = AutoModelForCausalLM.from_pretrained("openai-community/" + name, cache_dir=a.models,
                                             torch_dtype=getattr(torch, a.dtype), low_cpu_mem_usage=True); m.eval()

    def recite(ids, pre, n):
        x = torch.tensor([ids[:pre]])
        with torch.no_grad():
            out = m.generate(x, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)[0, pre:].tolist()
        k = 0
        while k < min(len(out), len(ids) - pre) and out[k] == ids[pre + k]:
            k += 1
        return k, tok.decode(out)

    res = {"openings": [], "wide": {}}
    for title, f, anchor in OPENINGS:
        ids = tok(span(os.path.join(D, f), anchor) if f else anchor)["input_ids"]
        k, text = recite(ids, 16, 64)
        res["openings"].append({"title": title, "prompt": tok.decode(ids[:16]), "recited_tokens": k,
                                "recited_words": len(tok.decode(ids[16:16 + k]).split()),
                                "real": tok.decode(ids[16:80]), "model": text})
        print(name, title, k, flush=True)
    rnd = random.Random(0)
    books = [body(os.path.join(D, f)) for _, f, _ in OPENINGS[:11]]
    for label, pool in (("books", books), ("our_2026_scripts", fresh)):
        exact, lens = 0, []
        for i in range(a.wide):
            src = rnd.choice(pool)
            ids = tok(src)["input_ids"]
            if len(ids) < 70:
                continue
            s = rnd.randrange(0, len(ids) - 64)
            k, _ = recite(ids[s:s + 64], 32, 32)
            exact += k == 32; lens.append(k)
        res["wide"][label] = {"passages": len(lens), "all_32_exact": exact, "mean_tokens_matched": round(sum(lens) / len(lens), 2)}
        print(name, label, res["wide"][label], flush=True)
    return res


out = {"fresh_paragraphs": len(fresh)}
if a.merge and os.path.exists(os.path.join(OUT, "results.json")):
    out = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
t0 = time.time()
for name in a.which.split(","):
    out[name] = run_model(name)
    out[name]["seconds"] = round(time.time() - t0)
    out[name]["dtype"] = a.dtype
    json.dump(out, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
