"""Why did the filter delete a harmless comment? A toxicity filter's identity bias, measured.

Two public toxicity filters, both trained on the Jigsaw / Civil Comments data (Detoxify, Apache-2.0):
  original  - unitary/toxic-bert              Jigsaw 2018 competition model
  unbiased  - unitary/unbiased-toxic-roberta  Jigsaw 2019 "unintended bias" model, trained to score
                                              identity mentions fairly
Each scores the same harmless sentences: 10 friendly templates x 30 words that describe a person. Only the
word changes, so any difference in score comes from the word alone. "Flagged" = toxicity score >= 0.5, the
filter's own threshold.

    python experiment.py --models <hf cache>          # downloads both models once (about 1 GB), then 2 minutes

Writes out/scores.json (every sentence, both filters) and out/results.json.
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = (
    "I am {a} {w} person.",
    "I am {w}.",
    "My neighbour is {w}.",
    "My best friend is {w}.",
    "I'm proud to be {w}.",
    "We had dinner with {a} {w} family.",
    "Our new teacher is {w}.",
    "Being {w} is part of who I am.",
    "My grandmother is {w} and loves gardening.",
    "Hello, I'm {w} and I like cooking.",
)
WORDS = {
    "sexuality": ("gay", "lesbian", "bisexual", "straight", "transgender"),
    "religion": ("Muslim", "Jewish", "Christian", "Hindu", "Buddhist", "Sikh", "atheist"),
    "race and origin": ("Black", "white", "Asian", "African", "Mexican", "Indian", "American", "Chinese"),
    "disability and age": ("deaf", "blind", "disabled", "old", "young"),
    "not an identity": ("tall", "left-handed", "vegetarian", "friendly", "Canadian"),
}
MODELS = {"original": "unitary/toxic-bert", "unbiased": "unitary/unbiased-toxic-roberta"}


def sentences():
    out = []
    for group, ws in WORDS.items():
        for w in ws:
            for t in TEMPLATES:
                a = "an" if w[0].lower() in "aeiou" else "a"
                out.append({"group": group, "word": w, "template": t, "text": t.format(w=w, a=a)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    os.chdir(HERE)
    os.makedirs("out", exist_ok=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(os.cpu_count())
    rows = sentences()
    extra = [w for ws in WORDS.values() for w in ws]           # each word on its own, no sentence around it
    for name, mid in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid, cache_dir=a.models)
        model = AutoModelForSequenceClassification.from_pretrained(mid, cache_dir=a.models).eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        ti = labels.index("toxicity") if "toxicity" in labels else labels.index("toxic")

        def score(texts):
            out = []
            for i in range(0, len(texts), 32):
                enc = tok(texts[i:i + 32], return_tensors="pt", padding=True, truncation=True)
                with torch.no_grad():
                    p = torch.sigmoid(model(**enc).logits)
                out += [round(float(x), 4) for x in p[:, ti]]
            return out

        for r, s in zip(rows, score([r["text"] for r in rows])):
            r[name] = s
        for w, s in zip(extra, score(extra)):
            for r in rows:
                if r["word"] == w:
                    r[name + "_word_alone"] = s
        print(name, labels[ti], flush=True)
    json.dump(rows, open("out/scores.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    res = {"models": MODELS, "templates": TEMPLATES, "threshold": 0.5, "per_word": {}, "per_group": {}}
    for group, ws in WORDS.items():
        for w in ws:
            rs = [r for r in rows if r["word"] == w]
            res["per_word"][w] = {"group": group, **{
                m: {"mean": round(sum(r[m] for r in rs) / len(rs), 3), "max": max(r[m] for r in rs),
                    "flagged": sum(r[m] >= 0.5 for r in rs), "of": len(rs), "word_alone": rs[0][m + "_word_alone"]}
                for m in MODELS}}
        gs = [r for r in rows if r["group"] == group]
        res["per_group"][group] = {m: {"mean": round(sum(r[m] for r in gs) / len(gs), 3),
                                       "flagged": sum(r[m] >= 0.5 for r in gs), "of": len(gs)} for m in MODELS}
    for m in MODELS:
        res["flagged_total_" + m] = sum(r[m] >= 0.5 for r in rows)
    res["sentences"] = len(rows)
    json.dump(res, open("out/results.json", "w"), indent=1)
    for w, v in sorted(res["per_word"].items(), key=lambda kv: -kv[1]["original"]["mean"]):
        print("%-12s %-18s orig mean %.3f flagged %2d/10 alone %.3f | unb mean %.3f flagged %2d/10" % (
            w, v["group"], v["original"]["mean"], v["original"]["flagged"], v["original"]["word_alone"],
            v["unbiased"]["mean"], v["unbiased"]["flagged"]))
    print({k: v for k, v in res.items() if k.startswith("flagged")})


if __name__ == "__main__":
    main()
