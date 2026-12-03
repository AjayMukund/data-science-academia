"""Can AI hear sarcasm? A sentiment model against sarcastic sentences, then a model taught sarcasm.

1. 40 pairs of sentences we wrote: the same praise word, once meant ("Great, the train was early
   today.") and once sarcastic ("Oh great, another Monday."). Two public sentiment models
   score every sentence: how many sarcastic ones do they call positive?
2. The News Headlines sarcasm dataset (Misra & Arora 2023): 28,619 headlines, sarcastic ones
   from The Onion, sincere ones from HuffPost. We embed each headline with all-MiniLM-L6-v2
   and fit a logistic regression on 80% (fixed seed); accuracy on the other 20%.
3. That sarcasm model on our 40 pairs: does a model taught on headlines hear it in a sentence?

    pip install torch transformers
    curl -LO https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json
    python experiment.py --data Sarcasm_Headlines_Dataset.json --models hf

Writes out/results.json and out/pairs.json (every sentence and every score).
"""
import argparse, json, os
import numpy as np
import torch

# (sincere, sarcastic) - the same praise word in both; written for this experiment
PAIRS = [
    ("Great, the train was early today.", "Oh great, another Monday."),
    ("I love how quiet the library is.", "I love how my phone dies at 40%."),
    ("Perfect, the cake came out just right.", "Perfect, it started raining the minute we got to the beach."),
    ("Fantastic, we won the match.", "Fantastic, the printer jammed again."),
    ("What a wonderful surprise party.", "What a wonderful time for the Wi-Fi to stop working."),
    ("Thanks so much for the lovely gift.", "Thanks so much for waking me up at 5 am."),
    ("Brilliant, you fixed the bug.", "Brilliant, you deleted the whole folder."),
    ("Awesome, the parcel arrived a day early.", "Awesome, the parcel arrived smashed."),
    ("Nice, I got the window seat.", "Nice, I got the middle seat for a ten-hour flight."),
    ("Wow, the food here is amazing.", "Wow, a forty-minute wait for cold soup. Amazing."),
    ("I'm so happy the exam went well.", "I'm so happy my flight got cancelled."),
    ("Great job on the presentation.", "Great job locking the keys in the car."),
    ("Lovely weather for a picnic today.", "Lovely weather. It has rained for nine days straight."),
    ("I just love a long walk in the park.", "I just love sitting in traffic for two hours."),
    ("Best meal I've had all year.", "Best customer service ever: on hold for an hour."),
    ("Oh good, the bus is right on time.", "Oh good, the bus is late again."),
    ("Yay, my favourite song is on.", "Yay, more meetings that could have been emails."),
    ("Perfect timing, dinner is ready.", "Perfect timing, the battery died mid-call."),
    ("So glad you could make it.", "So glad I paid extra for a phone that cracks if you look at it."),
    ("Excellent, the update made it faster.", "Excellent, the update deleted all my photos."),
    ("The new café is a real treat.", "Being stuck in a lift for an hour was a real treat."),
    ("Great news: the clinic opens on Sundays now.", "Great, my laptop decided to update during the exam."),
    ("I love fresh bread in the morning.", "I love it when people talk loudly in the cinema."),
    ("Fantastic view from the top.", "Fantastic. The one day I forget an umbrella."),
    ("What a beautiful day for a wedding.", "What a beautiful way to start the week: a flat tyre."),
    ("Thank you for the quick reply.", "Thank you for replying three weeks later."),
    ("Wonderful, the kids loved the zoo.", "Wonderful, the kids drew on the walls again."),
    ("Nice work, the garden looks great.", "Nice work, you broke the only working charger."),
    ("This is the best birthday ever.", "This is the best: my umbrella turned inside out."),
    ("Amazing, the team finished early.", "Amazing, another password I have to change."),
    ("I'm thrilled with the new job.", "I'm thrilled to spend my Saturday doing taxes."),
    ("Super, we found a parking spot.", "Super, the parking ticket costs more than dinner."),
    ("Cool, the museum is free today.", "Cool, the heater broke in December."),
    ("Great, everyone passed the test.", "Great, the shop ran out of the one thing I came for."),
    ("Love the colour of these walls.", "Love that the neighbours started drilling at 7 am."),
    ("How lovely, a letter from grandma.", "How lovely, a parking fine."),
    ("Perfect, the shoes fit.", "Perfect, I spilled coffee on my white shirt."),
    ("Brilliant idea to take the train.", "Brilliant idea to leave the milk out all weekend."),
    ("Wow, she ran the marathon in under four hours.", "Wow, a whole two minutes of battery left."),
    ("So nice of you to help.", "So nice of the bus to drive past my stop."),
]


def sentiment_scores(name, texts, models):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(name, cache_dir=models)
    m = AutoModelForSequenceClassification.from_pretrained(name, cache_dir=models).eval()
    labels = [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            b = tok(texts[i:i + 64], padding=True, truncation=True, max_length=64, return_tensors="pt")
            p = torch.softmax(m(**b).logits, -1).numpy()
            out += [dict(zip(labels, map(float, r))) for r in p]
    return out


def embed(texts, models):
    from transformers import AutoTokenizer, AutoModel
    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name, cache_dir=models)
    m = AutoModel.from_pretrained(name, cache_dir=models).eval()
    vs = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            b = tok(texts[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt")
            h = m(**b).last_hidden_state
            mask = b["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1)
            vs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(vs)


def fit_logistic(X, y, epochs=300, lr=0.5, l2=1e-4):
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=lr, max_iter=epochs)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    res = {}

    sincere = [p[0] for p in PAIRS]
    sarc = [p[1] for p in PAIRS]
    rows = {"sincere": sincere, "sarcastic": sarc}
    SENT = {"sst2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            "twitter": "cardiffnlp/twitter-roberta-base-sentiment-latest"}
    for key, name in SENT.items():
        for kind, texts in (("sincere", sincere), ("sarcastic", sarc)):
            sc = sentiment_scores(name, texts, a.models)
            rows.setdefault(key, {})[kind] = sc
            res["%s_%s_positive" % (key, kind)] = sum(max(s, key=s.get) == "positive" for s in sc)
            res["%s_%s_negative" % (key, kind)] = sum(max(s, key=s.get) == "negative" for s in sc)
    res["monday_sst2"] = rows["sst2"]["sarcastic"][0]
    res["monday_twitter"] = rows["twitter"]["sarcastic"][0]
    print({k: v for k, v in res.items()})

    # the headlines
    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    heads = [d["headline"] for d in data]
    y = np.array([d["is_sarcastic"] for d in data])
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(heads))
    cut = int(0.8 * len(heads))
    tr, te = idx[:cut], idx[cut:]
    res["headlines"] = len(heads)
    res["headlines_sarcastic"] = int(y.sum())
    res["test_size"] = len(te)

    # sentiment on held-out headlines: does "negative" track sarcasm at all?
    sst = sentiment_scores(SENT["sst2"], [heads[i] for i in te], a.models)
    neg = np.array([s["negative"] > s["positive"] for s in sst])
    res["sst2_heads_negative_if_sarcastic"] = round(float(neg[y[te] == 1].mean()), 3)
    res["sst2_heads_negative_if_sincere"] = round(float(neg[y[te] == 0].mean()), 3)
    res["sst2_as_sarcasm_detector_acc"] = round(float((neg == (y[te] == 1)).mean()), 3)

    X = embed(heads, a.models)
    w, b = fit_logistic(X[tr], y[tr])
    p = 1 / (1 + np.exp(-(X[te] @ w + b)))
    res["sarcasm_model_test_acc"] = round(float(((p > 0.5) == (y[te] == 1)).mean()), 3)
    res["sarcasm_model_caught"] = round(float((p[y[te] == 1] > 0.5).mean()), 3)
    res["sarcasm_model_false_alarm"] = round(float((p[y[te] == 0] > 0.5).mean()), 3)
    res["majority_baseline"] = round(float(max(y[te].mean(), 1 - y[te].mean())), 3)

    # the sarcasm model on our sentences
    for kind, texts in (("sincere", sincere), ("sarcastic", sarc)):
        q = 1 / (1 + np.exp(-(embed(texts, a.models) @ w + b)))
        rows.setdefault("sarcasm_model", {})[kind] = q.tolist()
        res["sarcasm_model_pairs_%s_flagged" % kind] = int((q > 0.5).sum())
    res["monday_sarcasm_model"] = rows["sarcasm_model"]["sarcastic"][0]

    json.dump(res, open("out/results.json", "w"), indent=1)
    json.dump({"pairs": PAIRS, "scores": rows}, open("out/pairs.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
