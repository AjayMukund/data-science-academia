# Sherlock cracked the Dancing Men code. Could a computer? Frequency analysis

The five messages in "The Adventure of the Dancing Men" hold 62 letters. A computer that learns English from seven Sherlock Holmes books (Project Gutenberg) and attacks text from the eighth: **frequency matching alone gets 27% of the story right; swapping letters while the text scores more like English on four-letter chunks, with the word breaks Holmes had, gets 61% ("Elsie" -> "Eague"). At 100 letters it cracks the code 95 times in 100.**

```bash
python experiment.py      # no word breaks; downloads the eight books on first run (plain Python), ~15 minutes
python with_spaces.py     # word breaks given, as the flags gave Holmes; ~10 minutes
```

See `FINDINGS.md`. Try: encrypt your own sentence and find the length where the computer starts to win.
