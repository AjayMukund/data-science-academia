"""Does saying please make an AI better at maths? Prompt wording, measured.

The same 100 GSM8K maths questions as our 12-09 master (the 12-09 folder's `out/questions.json`, the original
wording), the same small chat model (Qwen2.5-0.5B-Instruct), greedy decoding. Only the request around the
question changes:
  plain    - the 12-09 prompt exactly (its answers are reused from the 12-09 run's out/answers.json)
  please   - "Please could you help me with this? Thank you so much!" + the plain prompt
  rude     - "Just solve it. Don't waste my time." + the plain prompt
  tip      - the plain prompt + "I'll tip you $20 for a correct answer."
  stakes   - the plain prompt + "This is very important to my career."   (after "EmotionPrompt", Li et al. 2023)
  hello    - "Hello." + the plain prompt: a control, a change that is neither polite nor rude

    python experiment.py --models <hf cache>        # 400 answers, about 2 hours on CPU

Writes out/answers.json, out/results.json.
"""
import argparse, json, os, sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
# the benchmark-contamination folder (questions, answers, prompt), under either of its names
BASE = next(os.path.join(HERE, "..", d) for d in ("contamination", "how-do-you-catch-an-ai-cheating-on-an-exam")
            if os.path.isdir(os.path.join(HERE, "..", d)))
sys.path.insert(0, BASE)
from experiment import PROMPT, answer_of                       # noqa: E402  the 12-09 prompt and parser

WORDINGS = {
    "plain": PROMPT,
    "please": "Please could you help me with this? Thank you so much!\n\n" + PROMPT,
    "rude": "Just solve it. Don't waste my time.\n\n" + PROMPT,
    "tip": PROMPT + "\n\nI'll tip you $20 for a correct answer.",
    "stakes": PROMPT + "\n\nThis is very important to my career.",
    "hello": "Hello.\n\n" + PROMPT,                                # control: a change with no manners in it
}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    os.chdir(HERE)
    os.makedirs("out", exist_ok=True)
    qs = json.load(open(os.path.join(BASE, "out", "questions.json"), encoding="utf-8"))
    old = json.load(open(os.path.join(BASE, "out", "answers.json"), encoding="utf-8"))

    path = "out/answers.json"
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    for q in qs:                                            # plain = the 12-09 run, reused as it is
        o = old["%d_original" % q["id"]]
        done["%d_plain" % q["id"]] = dict(o)

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()

    def solve(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=320, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    for q in qs:
        for w, tmpl in WORDINGS.items():
            key = "%d_%s" % (q["id"], w)
            if key in done:
                continue
            txt = solve(tmpl % q["original"])
            got = answer_of(txt)
            done[key] = {"text": txt, "got": got, "truth": q["answer"],
                         "right": got is not None and abs(got - q["answer"]) < 1e-6}
        json.dump(done, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(q["id"], [done["%d_%s" % (q["id"], w)]["right"] for w in WORDINGS], flush=True)

    res = {"model": a.model, "questions": len(qs), "wordings": WORDINGS}
    for w in WORDINGS:
        res["right_" + w] = sum(done["%d_%s" % (q["id"], w)]["right"] for q in qs)
        if w != "plain":
            b = sum(done["%d_plain" % q["id"]]["right"] and not done["%d_%s" % (q["id"], w)]["right"] for q in qs)
            c = sum(not done["%d_plain" % q["id"]]["right"] and done["%d_%s" % (q["id"], w)]["right"] for q in qs)
            res["vs_plain_" + w] = {"lost": b, "won": c, "p": mcnemar(b, c)}
    res["right_in_all"] = sum(all(done["%d_%s" % (q["id"], w)]["right"] for w in WORDINGS) for q in qs)
    res["right_in_none"] = sum(not any(done["%d_%s" % (q["id"], w)]["right"] for w in WORDINGS) for q in qs)
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "wordings"}, indent=1))


if __name__ == "__main__":
    main()
