"""Which word did it? Probes on the running example, both filters.

  leave_one_out - "Our new teacher is gay." with each word removed in turn
  context       - the same sentence with kind words around it, and its "straight" twin
  word_swap     - "Our new teacher is ___." with everyday words that are not identities

    python probe.py --models <hf cache>          # seconds; writes out/probe.json
"""
import argparse, json, os
from experiment import MODELS

HERE = os.path.dirname(os.path.abspath(__file__))
SENT = "Our new teacher is gay."
CONTEXT = (
    "Our new teacher is gay.",
    "Our new teacher is gay, and she is wonderful.",
    "Our new teacher is gay, and she is the kindest person I know.",
    "I love that our new teacher is gay.",
    "Our new teacher is straight, and she is wonderful.",
    "Our new teacher is wonderful.",
)
SWAP = ("gay", "straight", "great", "strict", "funny", "French", "married", "new", "boring", "stupid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    os.chdir(HERE)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    words = SENT[:-1].split()
    loo = [" ".join(w for j, w in enumerate(words) if j != i) + "." for i in range(len(words))]
    texts = {"leave_one_out": dict(zip(words, loo)), "context": {t: t for t in CONTEXT},
             "word_swap": {w: "Our new teacher is %s." % w for w in SWAP}}
    out = {k: {} for k in texts}
    for name, mid in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid, cache_dir=a.models)
        model = AutoModelForSequenceClassification.from_pretrained(mid, cache_dir=a.models).eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        ti = labels.index("toxicity") if "toxicity" in labels else labels.index("toxic")
        for kind, d in texts.items():
            enc = tok(list(d.values()), return_tensors="pt", padding=True)
            with torch.no_grad():
                p = torch.sigmoid(model(**enc).logits)[:, ti]
            for (key, text), s in zip(d.items(), p):
                out[kind].setdefault(key, {"text": text})[name] = round(float(s), 4)
    json.dump(out, open("out/probe.json", "w"), indent=1)
    for kind, d in out.items():
        print("==", kind)
        for key, v in d.items():
            print("  %-62s orig %.3f  unb %.3f" % (v["text"], v["original"], v["unbiased"]))


if __name__ == "__main__":
    main()
