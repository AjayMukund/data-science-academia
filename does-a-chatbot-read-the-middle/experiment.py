"""Does a chatbot actually read the middle of a long document? Lost in the middle, measured.

Data: Liu et al., "Lost in the Middle: How Language Models Use Long Contexts" (TACL 2023), their released
multi-document QA set (github.com/nelson-liu/lost-in-the-middle, qa_data/20_total_documents): real Google
search questions (NaturalQuestions-Open), each with 20 Wikipedia passages, exactly one of which holds the answer.
The five files hold the SAME questions with the answer passage moved to position 1, 5, 10, 15 or 20.

A small chat model (Qwen2.5-0.5B-Instruct) answers with the paper's prompt and greedy decoding. An answer is
right when one of the accepted answers appears in it (the paper's normalised substring match). We also ask
every question with no passages at all (closed book), as the paper does.

    curl -LO .../qa_data/20_total_documents/nq-open-20_total_documents_gold_at_{0,4,9,14,19}.jsonl.gz  -> data/gold_<p>.jsonl.gz
    python experiment.py --n 200          # 1,200 answers, about 1-2 hours on CPU

Writes out/answers.json, out/results.json.
"""
import argparse, gzip, json, os, re, string, unicodedata

POS = [0, 4, 9, 14, 19]
HEAD = ("Write a high-quality answer for the given question using only the provided search results "
        "(some of which might be irrelevant).\n\n")


def norm(s):
    s = unicodedata.normalize("NFD", s).lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def right(pred, answers):
    p = norm(pred)
    return any(norm(a) in p for a in answers if norm(a))


def prompt(r, closed=False):
    if closed:
        return "Question: %s\nAnswer:" % r["question"]
    docs = "\n".join("Document [%d](Title: %s) %s" % (i + 1, c["title"], c["text"]) for i, c in enumerate(r["ctxs"]))
    return HEAD + docs + "\n\nQuestion: %s\nAnswer:" % r["question"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--recap", type=int, default=0, help="re-ask wrong answers cut off at 48 tokens with this cap")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    data = {}
    for p in POS:
        with gzip.open("data/gold_%d.jsonl.gz" % p, "rt", encoding="utf-8") as f:
            data[p] = [json.loads(next(f)) for _ in range(a.n)]
    for i in range(a.n):                              # the five files hold the same questions
        assert len({data[p][i]["question"] for p in POS}) == 1
        for p in POS:
            assert data[p][i]["ctxs"][p]["isgold"], (i, p)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()

    def ask(text, cap=48):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=cap, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), int(ids.shape[1])

    path = "out/answers.json"
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if a.recap:
        # Greedy decoding is deterministic, so a longer cap gives the same first 48 tokens and then continues:
        # re-asking only the wrong answers that ran into the 48-token cap equals running everything with cap 100
        # (the paper's limit). Right answers cannot change.
        for i in range(a.n):
            for p in ["closed"] + POS:
                key = "%d_%s" % (i, p)
                r = done[key]
                if r["right"] or r.get("cap") == a.recap or len(tok(r["text"])["input_ids"]) < 46:
                    continue
                src = data[0 if p == "closed" else p][i]
                txt, _ = ask(prompt(src, closed=(p == "closed")), cap=a.recap)
                assert txt.startswith(r["text"][:40]), key
                r.update(text=txt, cap=a.recap, right=right(txt, r["answers"]))
            json.dump(done, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            print("recap", i, flush=True)
    for i in range(a.n):
        for p in ["closed"] + POS:
            key = "%d_%s" % (i, p)
            if key in done:
                continue
            r = data[0 if p == "closed" else p][i]
            txt, ntok = ask(prompt(r, closed=(p == "closed")))
            done[key] = {"q": r["question"], "answers": r["answers"], "text": txt, "tokens": ntok,
                         "right": right(txt, r["answers"])}
        json.dump(done, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(i, [done["%d_%s" % (i, p)]["right"] for p in ["closed"] + POS], flush=True)

    res = {"model": a.model, "n": a.n}
    for p in ["closed"] + POS:
        res["right_%s" % p] = sum(done["%d_%s" % (i, p)]["right"] for i in range(a.n))
    res["mean_tokens"] = sum(done["%d_0" % i]["tokens"] for i in range(a.n)) / a.n
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
