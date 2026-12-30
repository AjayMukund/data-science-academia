# Is "anonymous" data really anonymous? Undoing a scrambled taxi number

In 2014 New York released 173 million taxi trips with every taxi number scrambled by MD5. The number patterns allow only
**18,278,000** taxis, so we scramble them all and look up the answer: **21 seconds** on a laptop.

```bash
python unhash.py       # no packages needed; about 20 seconds if the computer is not busy, writes unhash.json
```

The three taxi numbers in the script are made up, and no real trip data is used. See `FINDINGS.md`.
Try: add a secret word before each number (a "salt") and see what happens to the lookup.
