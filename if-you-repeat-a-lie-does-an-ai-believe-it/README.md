# If you repeat a lie, does an AI believe it?

A very small open chatbot (Qwen2.5-0.5B-Instruct) is told that the wrong city is the capital, up to ten times, and is then asked.
Over 30 countries it names **24** capitals with no lie, then **19**, **11** and **6** after one, two and three repeats, and **3**
after five. Three different people saying it once each: **0**. One true sentence placed last: **29**.

```bash
pip install torch transformers
python repeat.py Qwen/Qwen2.5-0.5B-Instruct
```

See `FINDINGS.md`. Try a bigger chatbot, or write a better warning than ours.
