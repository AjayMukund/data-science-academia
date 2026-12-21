"""Does an AI think in English, even when it speaks French? The logit lens, measured (after Wendler et al., "Do Llamas
Work in English?", ACL 2024).

Model: Qwen2.5-0.5B (base; 24 layers). Task: translate a French noun into Chinese, shown five worked pairs first:
    Français: "fleur" - 中文: "花"  ...  Français: "<word>" - 中文: "
The next token should be the Chinese word. Logit lens: at every layer, take the hidden state at that last position,
pass it through the model's final norm and output layer, and read off the probabilities, as if the model had to
answer from that layer. We compare the probability of the Chinese answer's first token with the probability of the
ENGLISH word's first token (with or without a leading space or a capital; English is never in the prompt).
Second direction: Chinese -> French. Cognates (table, train, musique...) are left out.

    python experiment.py --models <hf cache>          # a few minutes on CPU
Writes out/results.json.
"""
import argparse, json, os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--models", default=None)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(6)

WORDS = [  # French, English, Chinese
    ("fleur", "flower", "花"), ("montagne", "mountain", "山"), ("eau", "water", "水"), ("feu", "fire", "火"),
    ("livre", "book", "书"), ("chien", "dog", "狗"), ("chat", "cat", "猫"), ("arbre", "tree", "树"),
    ("soleil", "sun", "太阳"), ("lune", "moon", "月亮"), ("étoile", "star", "星星"), ("oiseau", "bird", "鸟"),
    ("poisson", "fish", "鱼"), ("cheval", "horse", "马"), ("voiture", "car", "汽车"), ("porte", "door", "门"),
    ("main", "hand", "手"), ("œil", "eye", "眼睛"), ("cœur", "heart", "心"), ("pluie", "rain", "雨"),
    ("neige", "snow", "雪"), ("vent", "wind", "风"), ("mer", "sea", "海"), ("pierre", "stone", "石头"),
    ("pain", "bread", "面包"), ("lait", "milk", "牛奶"), ("sel", "salt", "盐"), ("sucre", "sugar", "糖"),
    ("thé", "tea", "茶"), ("vin", "wine", "酒"), ("roi", "king", "国王"), ("enfant", "child", "孩子"),
    ("femme", "woman", "女人"), ("homme", "man", "男人"), ("ville", "city", "城市"), ("école", "school", "学校"),
    ("chaise", "chair", "椅子"), ("lit", "bed", "床"), ("couteau", "knife", "刀"), ("papier", "paper", "纸"),
    ("argent", "money", "钱"), ("nuit", "night", "夜晚"), ("nuage", "cloud", "云"), ("forêt", "forest", "森林"),
    ("île", "island", "岛"), ("pont", "bridge", "桥"), ("bateau", "boat", "船"), ("avion", "plane", "飞机"),
    ("ami", "friend", "朋友"), ("sang", "blood", "血"), ("dent", "tooth", "牙齿"), ("pomme", "apple", "苹果"),
    ("oignon", "onion", "洋葱"), ("clé", "key", "钥匙"), ("fenêtre", "window", "窗户"), ("mur", "wall", "墙"),
    ("toit", "roof", "屋顶"), ("herbe", "grass", "草"), ("feuille", "leaf", "叶子"), ("cuillère", "spoon", "勺子"),
]
SHOTS = [("maison", "house", "房子"), ("verre", "glass", "玻璃"), ("chemise", "shirt", "衬衫"),
         ("oreille", "ear", "耳朵"), ("plage", "beach", "海滩")]

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", cache_dir=a.models)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", cache_dir=a.models, torch_dtype=torch.float32)
model.eval()
L = model.config.num_hidden_layers


def first_ids(word, variants=True):
    forms = [word, " " + word, word.capitalize(), " " + word.capitalize()] if variants else [word]
    return sorted({tok(f, add_special_tokens=False)["input_ids"][0] for f in forms})


def lens(prompt):
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        hs = model(**ids, output_hidden_states=True).hidden_states   # embeddings + one per layer
        probs = [torch.softmax(model.lm_head(model.model.norm(h[0, -1])), -1) for h in hs[1:]]
    return probs


def run(src_key, tgt_key, src_label, tgt_label):
    k = {"fr": 0, "en": 1, "zh": 2}
    shots = "".join('%s: "%s" - %s: "%s"\n' % (src_label, s[k[src_key]], tgt_label, s[k[tgt_key]]) for s in SHOTS)
    rows = []
    for w in WORDS:
        tgt_ids = first_ids(w[k[tgt_key]], variants=(tgt_key != "zh"))
        en_ids = [i for i in first_ids(w[1]) if i not in tgt_ids]
        src_ids = set(first_ids(w[k[src_key]], variants=(src_key != "zh")))
        en_ids = [i for i in en_ids if i not in src_ids]
        probs = lens(shots + '%s: "%s" - %s: "' % (src_label, w[k[src_key]], tgt_label))
        p_t = [float(p[tgt_ids].sum()) for p in probs]
        p_e = [float(p[en_ids].sum()) if en_ids else 0.0 for p in probs]
        top = [tok.decode([int(p.argmax())]) for p in probs]
        rows.append({"word": w, "p_target": p_t, "p_english": p_e, "top": top,
                     "final_right": int(probs[-1].argmax()) in tgt_ids})
    pt = np.array([r["p_target"] for r in rows]); pe = np.array([r["p_english"] for r in rows])
    summary = {"words": len(rows), "final_right": sum(r["final_right"] for r in rows),
               "mean_p_target_by_layer": [round(float(v), 4) for v in pt.mean(0)],
               "mean_p_english_by_layer": [round(float(v), 4) for v in pe.mean(0)],
               "english_beats_target_by_layer": [int(v) for v in (pe > pt).sum(0)],
               "english_top1_by_layer": [sum(1 for r in rows if r["top"][l].strip().lower() == r["word"][1]) for l in range(L)],
               "words_where_english_top1_somewhere": sum(1 for r in rows if any(t.strip().lower() == r["word"][1] for t in r["top"])),
               "peak_english_layer": int(pe.mean(0).argmax()) + 1}
    return summary, rows


res = {"model": "Qwen/Qwen2.5-0.5B", "layers": L}
for name, args in (("fr_to_zh", ("fr", "zh", "Français", "中文")), ("zh_to_fr", ("zh", "fr", "中文", "Français"))):
    s, rows = run(*args)
    res[name] = s; res[name + "_rows"] = rows
    print(name, json.dumps(s), flush=True)
ex = [r for r in res["fr_to_zh_rows"] if r["word"][0] == "fleur"][0]
res["example_fleur"] = {"top_by_layer": ex["top"], "p_zh": [round(v, 4) for v in ex["p_target"]],
                        "p_en": [round(v, 4) for v in ex["p_english"]]}
print("fleur", ex["top"])
json.dump(res, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
