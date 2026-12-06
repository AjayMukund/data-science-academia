"""Did the AI ace the exam because it had seen the answers? Benchmark contamination, measured.

GSM8K (Cobbe et al. 2021, MIT licence): grade-school maths word problems, each with a worked
solution whose every step is written as <<expression=result>>. A model's GSM8K score is
widely published. We take the first 100 test questions and make two new versions of each:

  names   - every first name swapped (the sums are untouched, so the answer is the same)
  numbers - names swapped AND the numbers changed; the worked solution's own steps are
            re-run on the new numbers, so the new answer is exact. A question is used only
            when every number in its steps can be traced to the question, to an earlier step,
            or to a fixed constant (2 for "half", 60 minutes, 100 per cent ...), and every new
            step stays a whole, non-negative number.

The same small model answers all three (greedy, the same prompt). Then a memory probe: shown
the first half of a question, does the model continue it word for word?

    pip install torch transformers
    curl -LO https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
    python experiment.py --data test.jsonl --models hf        # 300 answers, about an hour on CPU

Writes out/questions.json (all three versions + answers), out/answers.json, out/results.json.
"""
import argparse, json, os, re
import numpy as np

NAMES = """Janet James John Mary Robert Patricia Michael Jennifer William Linda David Elizabeth Richard Barbara
Joseph Susan Thomas Jessica Charles Sarah Christopher Karen Daniel Nancy Matthew Lisa Anthony Betty Mark Margaret
Donald Sandra Steven Ashley Paul Kimberly Andrew Emily Joshua Donna Kenneth Michelle Kevin Dorothy Brian Carol George
Amanda Edward Melissa Ronald Deborah Timothy Stephanie Jason Rebecca Jeffrey Sharon Ryan Laura Jacob Cynthia Gary
Kathleen Nicholas Amy Eric Shirley Jonathan Angela Stephen Helen Larry Anna Justin Brenda Scott Pamela Brandon Nicole
Benjamin Emma Samuel Samantha Gregory Katherine Frank Christine Alexander Debra Raymond Rachel Patrick Catherine Jack
Carolyn Dennis Janet Jerry Ruth Tyler Maria Aaron Heather Jose Diane Adam Virginia Henry Julie Nathan Joyce Douglas
Victoria Zachary Olivia Peter Kelly Kyle Christina Walter Lauren Ethan Joan Jeremy Evelyn Harold Judith Keith Megan
Christian Cheryl Roger Andrea Noah Hannah Gerald Martha Carl Jacqueline Terry Frances Sean Gloria Austin Ann Arthur
Teresa Lawrence Kathryn Jesse Sara Dylan Janice Bryan Jean Joe Alice Jordan Madison Billy Doris Bruce Abigail Albert
Julia Willie Judy Gabriel Grace Logan Denise Alan Amber Juan Marilyn Wayne Beverly Roy Danielle Ralph Theresa Randy
Sophia Eugene Marie Vincent Diana Russell Brittany Elijah Natalie Louis Isabella Bobby Charlotte Philip Rose Johnny
Alexis Kaylee Tom Tim Ben Sam Max Leo Mia Ella Zoe Lily Toby Josh Mike Jim Bob Tina Gina Carla Marco Rosa Ali Raj
Priya Kylie Mark Jenna Brady Darrell Terry Carly Marissa Jerome Mandy Greg Rory Gail Kim Stan Becky Tara""".split()
NEW_NAMES = """Asha Bruno Chidi Dara Esme Farid Gita Hugo Ines Jonas Kofi Lena Mateo Nia Omar Petra Quinn Ravi Saba
Teo Uma Viktor Wren Yara Zane Amara Bilal Cleo Dmitri Elif Femi Greta Hamid Iris Jun Kaia Lars Maya Nikhil Oona
Pablo Rhea Soren Tavi Ugo Vera Wanda Xavi Yusuf Zara""".split()
NAME_SET = set(NAMES)
STOP = set("""The A An If How What Who When Where Which Each Every In On At After Before Then There It Its His Her
She He They Their This That These Those One Two Three Four Five Six Seven Eight Nine Ten Monday Tuesday Wednesday
Thursday Friday Saturday Sunday January February March April May June July August September October November
December Mr Mrs Ms Dr Christmas Halloween Easter Thanksgiving For From To Of And But So As By With All Some Most
Half Twice Today Yesterday Tomorrow Last Next During While Since Until Because Although Mount Lake River You We
Our My Your Is Are Was Were Do Does Did Can Could Will Would Should Also Both Only First Second Third Find Calculate
American English French Spanish Chinese Indian New Mondays Tuesdays Wednesdays Thursdays Fridays Saturdays Sundays
Market Museum Entomology Farmers Pizzas Post San Soda""".split())   # checked by hand on the 100 questions used
# numbers a solution may use that never came from the question's digits
CONST = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 24, 30, 31, 52, 60, 100, 365, 1000, 0.5, 0.25, 0.1}
NUM = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?![\w])")


def as_num(s):
    v = float(s.replace(",", ""))
    return int(v) if v == int(v) else v


def fmt(v):
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return "{:,}".format(v) if isinstance(v, int) and v >= 10000 else str(v)


def steps(answer):
    return re.findall(r"<<([^=<>]+)=([^<>]+)>>", answer)


def final(answer):
    return as_num(answer.split("####")[-1].strip())


def safe_eval(expr):
    if not re.fullmatch(r"[\d\s.+\-*/()]+", expr):
        raise ValueError(expr)
    return eval(expr, {"__builtins__": {}})


def swap_names(q, rng):
    caps = re.findall(r"\b[A-Z][a-z]+\b", q)
    mid = set(re.findall(r"(?<=[a-z,] )[A-Z][a-z]+\b", q))    # capitalised mid-sentence: a name or a place
    found = [w for w in caps if w not in STOP and (w in NAME_SET or w in mid or caps.count(w) > 1)]
    mapping, pool = {}, list(rng.permutation(NEW_NAMES))
    for w in found:
        if w not in mapping:
            mapping[w] = str(pool.pop())
    if mapping:
        q = re.sub(r"\b(%s)\b" % "|".join(map(re.escape, mapping)), lambda m: mapping[m.group(1)], q)
    return q, mapping


def nudge(n, rng):
    if n < 20:
        c = [n + d for d in (-3, -2, -1, 1, 2, 3) if n + d >= 3]
    else:
        step = 10 if n % 10 == 0 else 5 if n % 5 == 0 else 1
        c = sorted({int(round(n * f / step)) * step for f in (0.7, 0.8, 0.9, 1.1, 1.2, 1.3)} - {n})
        c = [x for x in c if x >= 3]
    if n <= 100:
        c = [x for x in c if x <= 100]       # scores and percentages stay possible
    return int(rng.choice(c))


def change_numbers(q, answer, rng, tries=40):
    """New numbers for the question's digits; re-run the solution's steps. None if not traceable."""
    qnums = [as_num(m) for m in NUM.findall(q)]
    movable = sorted({n for n in qnums if isinstance(n, int) and n not in CONST})
    if not movable:
        return None
    st = steps(answer)
    if not st:
        return None
    # a question number the steps never use was used in the reasoning (e.g. "the lowest score is 71"):
    # changing it could change the reasoning itself, so the question is skipped
    used = {as_num(t) for e, _ in st for t in NUM.findall(e)}
    if any(n not in used for n in movable):
        return None
    # the calendar does not stretch: at most 52 weeks a year, 12 months, 7 days a week, 24 hours a day
    caps = {}
    for m in NUM.finditer(q):
        after = q[m.end():m.end() + 30].lower()
        for pat, cap in ((r"\s*weeks? (a|per|in a|each) year", 52), (r"\s*months?", 12),
                         (r"\s*days? (a|per|in a|each) week", 7), (r"\s*hours? (a|per|in a|each) day", 24)):
            if re.match(pat, after):
                caps[as_num(m.group(0))] = cap
    try:
        if final(answer) != as_num(st[-1][1].strip().lstrip("$")):
            return None              # the last step is not the final answer: skip
    except ValueError:
        return None
    for _ in range(tries):
        new = {n: nudge(n, rng) for n in movable}
        if any(new.get(n, n) > cap for n, cap in caps.items()):
            continue
        results, ok = {}, True       # original result -> new result
        for expr, res in st:
            try:
                r0 = as_num(res.strip().lstrip("$").rstrip("%"))
            except ValueError:
                ok = False; break
            bad = []

            def rep(m):                          # one pass: a replaced number is never replaced again
                v = as_num(m.group(0))
                in_q, in_r = v in new, v in results
                if in_r and ((in_q and new[v] != results[v]) or (v in CONST and results[v] != v)):
                    bad.append(v)                # ambiguous: an earlier result, or a question number / constant
                    return m.group(0)
                if in_r:
                    return str(results[v])
                if in_q:
                    return str(new[v])
                if v in CONST or v in qnums:
                    return m.group(0)
                bad.append(v)                    # a number we cannot trace
                return m.group(0)
            e2 = NUM.sub(rep, expr)
            if bad:
                ok = False; break
            try:
                r1 = safe_eval(e2.replace(",", ""))
            except Exception:
                ok = False; break
            if abs(r1 - round(r1)) > 1e-9 or r1 < 0:
                ok = False; break
            if r0 in results and results[r0] != int(round(r1)):
                ok = False; break                # two steps had the same result and now differ
            results[r0] = int(round(r1))
        if not ok:
            continue
        ans = results.get(final(answer))
        if ans is None or ans <= 0 or ans == final(answer):
            continue
        q2 = NUM.sub(lambda m: fmt(new[as_num(m.group(0))]) if as_num(m.group(0)) in new else m.group(0), q)
        return q2, ans, {str(k): v for k, v in new.items()}
    return None


PROMPT = "Solve this problem. Show short working, then end with: The answer is <number>.\n\n%s"


def answer_of(text):
    m = re.findall(r"answer is[:\s$]*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    try:
        return as_num(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    rng = np.random.default_rng(0)

    qs = []
    for i, r in enumerate(rows):
        ch = change_numbers(r["question"], r["answer"], rng)
        if ch is None:
            continue
        named, mp = swap_names(r["question"], rng)
        num_q, num_ans, newn = ch
        if mp:
            num_q = re.sub(r"\b(%s)\b" % "|".join(map(re.escape, mp)), lambda m: mp[m.group(1)], num_q)
        qs.append({"id": i, "original": r["question"], "answer": final(r["answer"]),
                   "names": named, "name_map": mp, "numbers": num_q, "numbers_answer": num_ans, "number_map": newn})
        if len(qs) == a.n:
            break
    json.dump(qs, open("out/questions.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("built", len(qs), "from the first", qs[-1]["id"] + 1, "test questions;",
          sum(bool(q["name_map"]) for q in qs), "have a name")
    if a.build_only:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.models)
    model = AutoModelForCausalLM.from_pretrained(a.model, cache_dir=a.models, torch_dtype=torch.float32).eval()

    def solve(text):
        msgs = [{"role": "user", "content": PROMPT % text}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=320, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    ans_path = "out/answers.json"
    done = json.load(open(ans_path, encoding="utf-8")) if os.path.exists(ans_path) else {}
    for q in qs:
        for kind, truth in (("original", q["answer"]), ("names", q["answer"]), ("numbers", q["numbers_answer"])):
            key = "%d_%s" % (q["id"], kind)
            if key in done:
                continue
            txt = solve(q[kind])
            got = answer_of(txt)
            done[key] = {"text": txt, "got": got, "truth": truth, "right": got is not None and abs(got - truth) < 1e-6}
            json.dump(done, open(ans_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(q["id"], [done["%d_%s" % (q["id"], k)]["right"] for k in ("original", "names", "numbers")], flush=True)

    res = {"model": a.model, "questions": len(qs)}
    for kind in ("original", "names", "numbers"):
        res["right_" + kind] = sum(done["%d_%s" % (q["id"], kind)]["right"] for q in qs)
    res["right_original_wrong_numbers"] = sum(done["%d_original" % q["id"]]["right"] and not done["%d_numbers" % q["id"]]["right"] for q in qs)
    res["wrong_original_right_numbers"] = sum(not done["%d_original" % q["id"]]["right"] and done["%d_numbers" % q["id"]]["right"] for q in qs)
    json.dump(res, open("out/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
