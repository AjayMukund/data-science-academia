"""Where does the model look? Attention to each of the 20 passages, measured.

For the same questions as experiment.py, we run the prompt once (no generation) and record, in every layer and head,
how the LAST prompt token (the moment just before it starts answering) spreads its attention over the prompt. We sum
that attention over each passage's tokens, then average over heads and layers. Run for the answer passage at position
1, 10 and 20.

    python attention.py --n 30            # about 30 minutes on CPU

Writes out/attention.json: share of attention per passage slot (1-20), on the instructions, on the question, and on the
answer passage at each position.
"""
import argparse, gzip, json, os
import numpy as np
from experiment import HEAD, prompt

POS = [0, 9, 19]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    rows = []                                          # one [heads, seq] last-row attention per layer, per call

    def hook(mod, inp, out):
        w = out[1]
        rows.append(w[0, :, -1, :].mean(0).detach().cpu().numpy())     # mean over heads, last query row
        return (out[0], None) + tuple(out[2:])

    for layer in model.model.layers:
        layer.self_attn.register_forward_hook(hook)

    res = {"model": a.model, "n": a.n, "slot_share": {}, "gold_share": {}, "instr_share": {}, "question_share": {}}
    for p in POS:
        data = []
        with gzip.open("data/gold_%d.jsonl.gz" % p, "rt", encoding="utf-8") as f:
            for _ in range(a.n):
                data.append(json.loads(next(f)))
        slots, gold, instr, ques = [], [], [], []
        for r in data:
            text = prompt(r)
            chat = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                           tokenize=False)
            enc = tok(chat, return_offsets_mapping=True, return_tensors="pt")
            offs = enc["offset_mapping"][0].numpy()
            start = chat.index(text)
            # character spans of each passage line, the instructions and the question, inside the chat string
            spans, cur = [], start + len(HEAD)
            for i, c in enumerate(r["ctxs"]):
                line = "Document [%d](Title: %s) %s" % (i + 1, c["title"], c["text"])
                s = chat.index(line, cur)
                spans.append((s, s + len(line)))
                cur = s + len(line)
            qs = chat.index("Question: ", cur)
            rows.clear()
            with torch.no_grad():
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_attentions=True)
            att = np.mean(rows, 0)                     # mean over layers
            mid = (offs[:, 0] + offs[:, 1]) / 2

            def mass(lo, hi):
                return float(att[(mid >= lo) & (mid < hi)].sum())
            sl = [mass(s, e) for s, e in spans]
            slots.append(sl)
            gold.append(sl[p])
            instr.append(mass(start, start + len(HEAD)))
            ques.append(mass(qs, start + len(text)))
            print(p, len(slots), "gold %.4f" % sl[p], "first %.4f" % sl[0], flush=True)
        res["slot_share"][p + 1] = list(np.mean(slots, 0))
        res["gold_share"][p + 1] = float(np.mean(gold))
        res["instr_share"][p + 1] = float(np.mean(instr))
        res["question_share"][p + 1] = float(np.mean(ques))
        json.dump(res, open("out/attention.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("gold_share", "instr_share", "question_share")}, indent=1))


if __name__ == "__main__":
    main()
