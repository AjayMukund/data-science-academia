# Can an AI say the alphabet backwards?

Qwen2.5-0.5B-Instruct recites A to Z perfectly. Asked for Z to A it says `YXJQVQH`. It names the letter after another
**23 times in 25** and the letter before **3 times in 25**, but the number before **24 times in 25**.

```bash
pip install torch transformers
python backwards.py    # both directions for letters, days, months and numbers -> backwards.json (two to five minutes)
python why.py          # three in a row going up or down, and the code it writes -> why.json
```

See `FINDINGS.md`. Try: a bigger model (`python backwards.py <model name>`), or the notes of a scale.
