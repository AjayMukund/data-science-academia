# How does a zip file shrink a whole book? Huffman coding on Moby-Dick

Moby-Dick (Project Gutenberg #2701) is **1,218,973 characters, 1,206 KB** at 8 bits each. A Huffman code built from the book's own letter counts gives "e" and the space 3 bits and "z" 11, averaging **4.52 bits (673 KB)**, within 0.03 bits of the 4.49-bit entropy limit for coding one character at a time. zip (DEFLATE) reaches **3.28 bits (488 KB, 59.5% smaller)** by replacing repeats like "the whale" (437 times) with pointers first. Zip the zip and it grows by 161 bytes.

```bash
python experiment.py      # standard library only; downloads the book from gutenberg.org, writes results.json
```

The script checks its own code: prefix-free (Kraft sum exactly 1) and the whole book encodes and decodes back exactly. See `FINDINGS.md`. Try: code pairs of letters instead of single ones, and watch the bits per letter drop below 4.49.
