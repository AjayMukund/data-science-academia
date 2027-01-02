"""England's 39 historic counties: who touches whom, and the fewest colours that work."""
import itertools, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'borders.json')))
NAMES, EDGES = D['counties'], {tuple(sorted(e)) for e in D['borders']}
NEXT = {i: {b if a == i else a for a, b in EDGES if i in (a, b)} for i in range(len(NAMES))}


def colour(k, done=None):
    """Try every way of using k colours, hardest county first. None means impossible."""
    done = done or {}
    if len(done) == len(NAMES):
        return done
    i = max((i for i in NEXT if i not in done), key=lambda i: (len({done[j] for j in NEXT[i] if j in done}), len(NEXT[i])))
    for c in range(min(k, len(set(done.values())) + 1)):             # a brand-new colour is worth trying only once
        if all(done.get(j) != c for j in NEXT[i]):
            found = colour(k, {**done, i: c})
            if found:
                return found
    return None


print(len(NAMES), 'counties,', len(EDGES), 'shared borders')
for k in (2, 3, 4):
    print(k, 'colours:', 'works' if colour(k) else 'impossible')
for four in itertools.combinations(range(len(NAMES)), 4):
    if all(pair in EDGES for pair in itertools.combinations(four, 2)):
        print('four that all touch each other:', ', '.join(NAMES[i] for i in four))
answer = colour(4)
for c in range(4):
    print('colour', c + 1, ':', ', '.join(NAMES[i] for i in sorted(answer) if answer[i] == c))
