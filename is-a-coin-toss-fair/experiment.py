"""350,757 real coin tosses: is heads as likely as tails, and does a coin land the way it started?"""
import csv, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [(int(r['same_side']), int(r['flips'])) for r in csv.DictReader(open(os.path.join(HERE, 'people.csv')))]   # one row a person
HEADS = 175421                                                       # from the paper's table by coin

same, flips = sum(a for a, _ in rows), sum(b for _, b in rows)
p = same / flips
print(f'{len(rows)} people, {flips:,} tosses')
print(f'heads: {HEADS / flips:.1%}')
print(f'landed the way it started: {p:.1%}, which is {same - flips / 2:,.0f} more than half')
z = (same - flips / 2) / math.sqrt(flips / 4)
print(f'chance of that many from a fair coin: about {.5 * math.erfc(z / math.sqrt(2)):.0e}')
print(f'people above half: {sum(a / b > .5 for a, b in rows)} of {len(rows)}')
print(f'1,000 tosses at 1 pound each, calling the starting side: about {1000 * (2 * p - 1):.0f} pounds up')
rng = np.random.default_rng(1)
print(f'chance of being ahead after 1,000: {(rng.binomial(1000, p, 400_000) > 500).mean():.2f}')
