# How does a phone know which language you're typing? Counting three-letter chunks

"Jeg elsker deg" is Norwegian, "jeg elsker dig" is Danish, and both mean "I love you". This script learns 16 languages
from up to 10,000 everyday sentences each, only by counting chunks of three letters. From the first word of a new sentence
it is right **62%** of the time, from three words **93%**, from eight **99%**.

```bash
# Python only, nothing to install. Sentences: Tatoeba, CC BY 2.0 FR
mkdir sentences
for c in cat dan deu eng fin fra ind ita nld nob pol por ron spa swe tur; do
  curl -L -o sentences/$c.bz2 https://downloads.tatoeba.org/exports/per_language/$c/${c}_sentences.tsv.bz2
done
python which_language.py sentences
```

See `FINDINGS.md`. Tatoeba grows every week, so your numbers can differ a little. Try: type a message in your own language,
one word at a time, by adding it to the list `E` in the script.
