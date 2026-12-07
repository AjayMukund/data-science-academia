"""The exact prompts shown on screen in the video, run once each (same model, greedy, chat template).

    python demo.py --models <hf cache>          # seconds; writes out/demo.json
"""
import argparse, json, os
from experiment import INSTRUCTION

HERE = os.path.dirname(os.path.abspath(__file__))
SHOWN = ["cat -> animal", "apple -> food", "wolf -> animal", "rice -> food"]
PROMPTS = {
    "zero_cat": INSTRUCTION + "\n\ncat ->",
    "zero_mouse": INSTRUCTION + "\n\nmouse ->",
    "zero_camel": INSTRUCTION + "\n\ncamel ->",
    "zero_horse": INSTRUCTION + "\n\nhorse ->",
    "four_horse": INSTRUCTION + "\n\n" + "\n".join(SHOWN + ["horse ->"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    os.chdir(HERE)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()
    out = {}
    for k, p in PROMPTS.items():
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False)
        out[k] = {"prompt": p, "reply": tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)}
        print(k, repr(out[k]["reply"]))
    json.dump(out, open("out/demo.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
