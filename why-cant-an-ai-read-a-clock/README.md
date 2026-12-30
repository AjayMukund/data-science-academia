# Why can't an AI read a clock? A famous model against 83 seconds of lessons

CLIP (2021) sees 144 drawn clocks. It knows every one is a clock, reads **2** right, and says eight o'clock for 68. A small
network trained from nothing on 7,200 drawings with their times reads **107 of 120** unseen times exactly and all of them to
within a minute, but none on a black face until it is shown a mix of styles.

```bash
pip install torch transformers pillow numpy
python read_clock.py openai/clip-vit-base-patch32
```

See `FINDINGS.md`. It draws its own clocks and takes about four minutes on a laptop. Try: add numerals, or a new style,
to `face()` and see what breaks.
