# How does a zip file shrink a whole book? (measured 2026-12-05)

Reproduce: `python experiment.py` (standard library only; downloads Moby-Dick, Project Gutenberg #2701, ~1.3 MB).
Text = the book between Gutenberg's START and END markers.

- **Moby-Dick: 1,218,973 characters** (212,796 words), 101 different symbols; 1,234,541 bytes as UTF-8 (1,206 KB).
- Plain text stores each character in **8 bits**; the smallest fixed-length code for 101 symbols is 7 bits.
- Counts: space 194,857 (16.0%); **e 116,792** (9.6%); t 86,112; a 75,896 ... **z 615**, q 1,247, x 1,022, j 835.
- **Huffman code built from the book's own counts: space and e get 3 bits** (`110`, `000`); t, a, o, n, s, i, h 4 bits;
  **z 11 bits**; capital X 17 bits. Checked: prefix-free (Kraft sum exactly 1) and the whole book round-trips.
- **Huffman average: 4.519 bits per character -> 673 KB (44.2% smaller).**
- **Entropy (the limit for coding one character at a time): 4.491 bits.** Huffman is within 0.03 bits of it.
- **zip (DEFLATE, level 9): 3.28 bits per character -> 488 KB (59.5% smaller)**: it beats the one-at-a-time limit by
  pointing back at repeats (LZ77) before Huffman-coding what is left. "whale" appears 911 times as a word; the string "the whale" 437 times (this counts "the whales" and "the whale-ship" too: zip sees strings, not words).
  bz2: 2.51 bits (374 KB); xz: 2.69 bits (400 KB).
- **The catch: zipping the zip makes it bigger**, 499,711 -> 499,872 bytes (+161). 1,234,541 random bytes zip to
  1,234,927 (+386): with no patterns left, there is nothing to squeeze.
