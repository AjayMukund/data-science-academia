"""Why does the same sentence cost more in Hindi? Token counts across languages, measured.

FLORES-200 (NLLB Team 2022, CC BY-SA 4.0): 1,012 sentences from English Wikinews, Wikivoyage and
Wikibooks, each translated by professionals into 200 languages - so every row means the same
thing in every language. We count the tokens four tokenizers need for each row in English,
Hindi, Bengali and Tamil, and the UTF-8 bytes the text takes.

    pip install tiktoken transformers
    curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar xzf flores200_dataset.tar.gz
    python experiment.py --flores flores200_dataset --models hf

Tokenizers: GPT-2 (2019), GPT-4's cl100k_base and GPT-4o's o200k_base (tiktoken), Qwen2.5 (2024).
Writes out/results.json and out/example.json (one sentence, piece by piece, in all four languages).
"""
import argparse, json, os
import numpy as np

LANGS = {"English": "eng_Latn", "Hindi": "hin_Deva", "Bengali": "ben_Beng", "Tamil": "tam_Taml"}


def load(flores, code):
    return open(os.path.join(flores, "devtest", code + ".devtest"), encoding="utf-8").read().splitlines()


def tokenizers(models):
    import tiktoken
    from transformers import AutoTokenizer
    gpt2 = AutoTokenizer.from_pretrained("openai-community/gpt2", cache_dir=models)
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", cache_dir=models)
    c100, o200 = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
    return {
        "GPT-2 (2019)": (lambda s: gpt2.encode(s), lambda ids: [gpt2.decode([i]) for i in ids]),
        "GPT-4 (cl100k)": (lambda s: c100.encode(s), lambda ids: [c100.decode_single_token_bytes(i) for i in ids]),
        "GPT-4o (o200k)": (lambda s: o200.encode(s), lambda ids: [o200.decode_single_token_bytes(i) for i in ids]),
        "Qwen2.5 (2024)": (lambda s: qwen.encode(s), lambda ids: [qwen.decode([i]) for i in ids]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flores", required=True)
    ap.add_argument("--models", default=None)
    ap.add_argument("--example", type=int, default=None, help="row to show piece by piece (default: picked below)")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    text = {lang: load(a.flores, code) for lang, code in LANGS.items()}
    n = len(text["English"])
    assert all(len(v) == n for v in text.values())
    toks = tokenizers(a.models)

    res = {"rows": n, "chars": {}, "bytes": {}, "words": {}, "tokens": {}}
    per = {}
    for lang, rows in text.items():
        res["chars"][lang] = int(sum(len(r) for r in rows))
        res["bytes"][lang] = int(sum(len(r.encode("utf-8")) for r in rows))
        res["words"][lang] = int(sum(len(r.split()) for r in rows))
    for name, (enc, _) in toks.items():
        res["tokens"][name] = {}
        for lang, rows in text.items():
            counts = [len(enc(r)) for r in rows]
            per[(name, lang)] = np.array(counts)
            res["tokens"][name][lang] = int(sum(counts))
        print(name, res["tokens"][name])

    res["ratio_to_english"] = {name: {lang: round(res["tokens"][name][lang] / res["tokens"][name]["English"], 2)
                                      for lang in LANGS} for name in toks}
    res["tokens_per_word"] = {name: {lang: round(res["tokens"][name][lang] / res["words"][lang], 2)
                                     for lang in LANGS} for name in toks}
    # how many of the 1,012 rows fit in an 8,000-token budget, in order
    res["rows_in_8000"] = {name: {lang: int(np.searchsorted(np.cumsum(per[(name, lang)]), 8000, side="right"))
                                  for lang in LANGS} for name in toks}
    # rows where Hindi needs at least N times English, under GPT-4
    r = per[("GPT-4 (cl100k)", "Hindi")] / per[("GPT-4 (cl100k)", "English")]
    res["gpt4_hindi_row_ratio"] = {"median": round(float(np.median(r)), 2), "min": round(float(r.min()), 2),
                                   "max": round(float(r.max()), 2)}

    # one short row, shown piece by piece: the shortest English row with 8-12 words
    ex = a.example
    if ex is None:
        cand = [i for i, s in enumerate(text["English"]) if 8 <= len(s.split()) <= 12]
        ex = min(cand, key=lambda i: len(text["English"][i]))
    show = {"row": ex}
    for lang in LANGS:
        show[lang] = {"text": text[lang][ex]}
        for name, (enc, pieces) in toks.items():
            ps = pieces(enc(text[lang][ex]))
            show[lang][name] = [p.decode("utf-8", "replace") if isinstance(p, bytes) else p for p in ps]
    json.dump(show, open("out/example.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "tokens"}, indent=1))
    for lang in LANGS:
        print(lang, show[lang]["text"], {k: len(v) for k, v in show[lang].items() if k != "text"})


if __name__ == "__main__":
    main()
