"""Cart-pole, taught from scratch: no rules given, +1 for every step the pole stays up.

The physics are the classic cart-pole (Barto, Sutton & Anderson 1983; the constants of
the common benchmark): a 1 kg cart on a 4.8 m track, a 0.1 kg pole 1 m long, a push of
10 N left or right fifty times a second. The game ends when the pole leans past 12
degrees, the cart leaves the track, or 500 steps (10 s) pass.

The learner is the simplest policy-gradient method (REINFORCE, Williams 1992): four
numbers ("dials") weigh what it sees - cart position, cart speed, pole angle, pole
spin - and the sum sets the chance of pushing right. After each game every dial is
nudged toward the pushes that came before long survival.

    python experiment.py                 # 20 learners, about a minute on CPU
    python experiment.py --no-edge       # the loophole: forget to end the game at the track's edge

Writes out/results.json (and out/<run>.json with one learner's game-by-game record).
"""
import argparse, json, math, os
import numpy as np

G, MC, MP, L, F, TAU = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02      # L = half the pole's length
TH_MAX, X_MAX, T_MAX = 12 * math.pi / 180, 2.4, 500


def step(s, push_right):
    x, v, th, w = s
    f = F if push_right else -F
    c, sn = math.cos(th), math.sin(th)
    tmp = (f + MP * L * w * w * sn) / (MC + MP)
    a_th = (G * sn - c * tmp) / (L * (4.0 / 3.0 - MP * c * c / (MC + MP)))
    a_x = tmp - MP * L * a_th * c / (MC + MP)
    return np.array([x + TAU * v, v + TAU * a_x, th + TAU * w, w + TAU * a_th])


def play(rng, wts, edge=True, learn=True, t_max=T_MAX):
    s = rng.uniform(-0.05, 0.05, 4)
    feats, acts, xs = [], [], [s[0]]
    for t in range(t_max):
        p = 1.0 / (1.0 + math.exp(-float(np.clip(wts @ s, -30, 30))))
        a = rng.random() < p
        feats.append((s, p)); acts.append(a)
        s = step(s, a)
        xs.append(s[0])
        if abs(s[2]) > TH_MAX or (edge and abs(s[0]) > X_MAX):
            return t + 1, feats, acts, xs
    return t_max, feats, acts, xs


def train(seed, episodes=1000, lr=0.1, edge=True, t_max=T_MAX, centre=False):
    rng = np.random.default_rng(seed)
    wts = np.zeros(4)
    lengths, dials, far = [], [], []
    base = 0.0
    for ep in range(episodes):
        n, feats, acts, xs = play(rng, wts, edge, t_max=t_max)
        lengths.append(n); far.append(float(np.max(np.abs(xs))))
        dials.append(wts.tolist())
        # reward-to-go: every step earns +1, so a push is credited with the steps that followed it
        r = np.ones(n) if not centre else 1.0 - np.abs(np.array(xs[1:n + 1])) / X_MAX
        g = np.cumsum(r[::-1])[::-1]
        base = 0.9 * base + 0.1 * g.mean()
        grad = np.zeros(4)
        for (s, p), a, gt in zip(feats, acts, g):
            grad += (float(a) - p) * s * (gt - base)
        wts = wts + lr * grad / n
    return lengths, dials, far, wts


def first(xs, pred):
    for i, x in enumerate(xs):
        if pred(i):
            return i + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learners", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--no-edge", action="store_true")
    ap.add_argument("--fix", choices=["none", "long", "centre"], default="none",
                    help="long: train on 60-second games; centre: a step counts less the further the cart is from the middle")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    edge = not a.no_edge
    tag = ("edge" if edge else "no_edge") + ("" if a.fix == "none" else "_" + a.fix)

    # a learner that has learned nothing: a coin decides every push
    rng = np.random.default_rng(0)
    coin = [play(rng, np.zeros(4), edge, t_max=T_MAX)[0] for _ in range(1000)]

    runs = []
    for seed in range(a.learners):
        lengths, dials, far, wts = train(seed, a.episodes, edge=edge, t_max=3000 if a.fix == "long" else T_MAX,
                                         centre=a.fix == "centre")
        lengths = [min(n, T_MAX) for n in lengths]
        hit = first(lengths, lambda i: lengths[i] == T_MAX)
        ten = first(lengths, lambda i: i >= 9 and all(x == T_MAX for x in lengths[i - 9:i + 1]))
        # test the finished learner: 100 fresh games, its own dice
        trng = np.random.default_rng(10_000 + seed)
        test = [play(trng, wts, edge) for _ in range(100)]
        runs.append({"seed": seed, "first_500": hit, "ten_in_a_row": ten,
                     "test_full": sum(t[0] == T_MAX for t in test),
                     "test_mean": float(np.mean([t[0] for t in test])),
                     "test_far_m": float(np.median([np.max(np.abs(t[3])) for t in test])),
                     "test_far_max_m": float(np.max([np.max(np.abs(t[3])) for t in test])),
                     "dials": wts.tolist()})
        # the same learner in a 60-second game: the score it was trained on stopped at 10 s
        lrng = np.random.default_rng(20_000 + seed)
        long = [play(lrng, wts, edge, t_max=3000) for _ in range(50)]
        runs[-1].update({"game60_full": sum(t[0] == 3000 for t in long),
                         "game60_edge": sum(t[0] < 3000 and abs(t[3][-1]) > X_MAX for t in long),
                         "game60_median_s": float(np.median([t[0] for t in long])) * TAU})
        if seed == 0:
            json.dump({"lengths": lengths, "dials": dials, "far": far}, open("out/%s_seed0.json" % tag, "w"))
        print(seed, runs[-1])

    hits = [r["first_500"] for r in runs if r["first_500"]]
    tens = [r["ten_in_a_row"] for r in runs if r["ten_in_a_row"]]
    res = {"edge": edge, "coin_mean_steps": float(np.mean(coin)), "coin_median": float(np.median(coin)),
           "coin_best": int(np.max(coin)),
           "learners": a.learners, "reached_500": len(hits),
           "median_first_500": float(np.median(hits)) if hits else None,
           "median_ten_in_a_row": float(np.median(tens)) if tens else None,
           "pass_10s": sum(r["test_full"] >= 95 for r in runs),
           "pass_10s_and_60s": sum(r["test_full"] >= 95 and r["game60_full"] >= 45 for r in runs),
           "game60_games_full": sum(r["game60_full"] for r in runs),
           "game60_games_edge": sum(r["game60_edge"] for r in runs),
           "runs": runs}
    json.dump(res, open("out/results_%s.json" % tag, "w"), indent=1, default=int)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1, default=int))


if __name__ == "__main__":
    main()
