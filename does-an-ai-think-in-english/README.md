# Does an AI think in English, even when it speaks French? The logit lens

Qwen2.5-0.5B translates French nouns into Chinese after five worked examples. At each of its 24 layers we read the
hidden state through the model's own final norm and output layer (the "logit lens"), as if it had to answer there.
For **école -> 学校**, layers 1-18 decode to junk; **"school"** is the top guess from layer 19 to 23 (14%, 41%, **80%**,
**82%**, 59%) while the Chinese answer sits at 3%; at the last layer 学校 takes 88% and "school" 0%. Across 60 nouns,
English rose above 20% for **14**; going Chinese -> French, English was ahead of the French at layer 21 for **31 of 60**.

```bash
pip install numpy torch transformers
python experiment.py            # downloads Qwen/Qwen2.5-0.5B (about 1 GB) on first run; about 3 minutes on CPU
python experiment.py --models <your Hugging Face cache folder>
```

See `FINDINGS.md`, including the limits: a rough lens, one small model, and English for some words, not all. After
nostalgebraist, "interpreting GPT: the logit lens" (2020) and Wendler et al., "Do Llamas Work in English?" (ACL 2024).
Try: another language pair, a bigger Qwen, or a model trained mostly on English.
