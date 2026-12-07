"""Can a chatbot learn a new rule from a few examples, without any training? In-context learning, measured.

One running example: sort words into two groups, animals and foods. The model (Qwen2.5-0.5B-Instruct, greedy
decoding, chat template) sees k worked examples in the prompt, then one new word, and must answer with one word.
Its weights never change: the only thing that differs between runs is the prompt.

Three label sets, the same words:
  real     - "animal" / "food"     the labels it already knows
  madeup   - "blicket" / "dax"     invented words: it cannot know which is which unless the examples teach it
  flipped  - "food" / "animal"     the real labels, swapped: follow the examples, or what it already knows?

k = 0, 1, 2, 4, 8, 16 examples; DRAWS random sets of examples per k; every test word in every draw.
Examples come from a pool that never overlaps the test words, and are balanced between the groups when k >= 2.

    python experiment.py --models <hf cache>          # about 20 minutes on CPU

Writes out/answers.json (every prompt and reply) and out/results.json.
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))

# Unambiguous everyday words: none is both (no chicken, turkey, lamb, fish, duck, salmon, crab).
ANIMALS = ("cat dog horse elephant giraffe zebra lion tiger bear wolf fox rabbit mouse squirrel deer camel monkey "
           "gorilla kangaroo koala panda hippo rhino leopard cheetah donkey goat sheep cow pig owl eagle parrot "
           "penguin frog snake lizard dolphin whale shark").split()
FOODS = ("apple banana orange mango grape cherry lemon peach pear melon bread cheese butter rice pasta pizza "
         "soup salad cake cookie biscuit muffin pancake noodle sandwich burger carrot potato tomato onion garlic "
         "cucumber broccoli spinach yogurt cereal toast pie chocolate waffle").split()
assert len(ANIMALS) == len(FOODS) == 40 and not set(ANIMALS) & set(FOODS)

LABELS = {"real": ("animal", "food"), "madeup": ("blicket", "dax"), "flipped": ("food", "animal")}
KS = (0, 1, 2, 4, 8, 16)
DRAWS = 10
TEST_PER_GROUP = 20                 # 20 animals + 20 foods held out as test words; the other 20 + 20 are examples
INSTRUCTION = "Answer with one word."


def split(seed=0):
    r = random.Random(seed)
    a, f = ANIMALS[:], FOODS[:]
    r.shuffle(a), r.shuffle(f)
    return (a[:TEST_PER_GROUP], f[:TEST_PER_GROUP]), (a[TEST_PER_GROUP:], f[TEST_PER_GROUP:])


def demos(pool, k, draw):
    """k (word, group) pairs, group 0 = animal, 1 = food; balanced for k >= 2, shuffled."""
    r = random.Random(1000 * k + draw)
    if k == 0:
        return []
    if k == 1:
        g = draw % 2
        return [(r.choice(pool[g]), g)]
    out = [(w, 0) for w in r.sample(pool[0], k // 2)] + [(w, 1) for w in r.sample(pool[1], k // 2)]
    r.shuffle(out)
    return out


def prompt(ex, word, labels):
    lines = ["%s -> %s" % (w, labels[g]) for w, g in ex]
    return INSTRUCTION + "\n\n" + "\n".join(lines + ["%s ->" % word])


def first_word(text):
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    os.chdir(HERE)
    os.makedirs("out", exist_ok=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()

    def reply(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    test, pool = split()
    path = "out/answers.json"
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    res = {"model": a.model, "instruction": INSTRUCTION, "labels": LABELS, "ks": KS, "draws": DRAWS,
           "test_words": {"animal": test[0], "food": test[1]}, "example_pool": {"animal": pool[0], "food": pool[1]}}
    for name, labels in LABELS.items():
        for k in KS:
            draws = 1 if k == 0 else DRAWS           # with no examples every draw is the same prompt
            right = said_label = said_true_meaning = n = 0
            for d in range(draws):
                ex = demos(pool, k, d)
                for g in (0, 1):
                    for w in test[g]:
                        key = "%s|%d|%d|%s" % (name, k, d, w)
                        if key not in done:
                            p = prompt(ex, w, labels)
                            done[key] = {"prompt": p, "reply": reply(p)}
                        got = first_word(done[key]["reply"])
                        n += 1
                        right += got == labels[g]
                        said_label += got in labels
                        said_true_meaning += got == ("animal", "food")[g]   # the real meaning, whatever the labels
            res["%s_k%d" % (name, k)] = {"n": n, "right": right, "pct": round(100 * right / n, 1),
                                         "said_a_label_pct": round(100 * said_label / n, 1),
                                         "said_true_meaning_pct": round(100 * said_true_meaning / n, 1)}
            json.dump(done, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            print(name, k, res["%s_k%d" % (name, k)], flush=True)
    json.dump(res, open("out/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
