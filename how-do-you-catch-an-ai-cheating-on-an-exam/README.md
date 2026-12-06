# How do you catch an AI cheating on an exam? Benchmark contamination, measured

GSM8K's maths test has been public since 2021, so a model may have read the answers. We rebuilt 100 test questions
twice, once with new names and once with new names and new numbers (each question's own worked solution re-run on the
new numbers, so every new answer is exact), and asked Qwen2.5-0.5B-Instruct all three: **45, 43 and 41 right**. With
new numbers it lost 14 questions and won back 10 (McNemar p = 0.54): chance-sized, no sign of memorising. A memory probe
agrees: shown the first half of a question, the base model continues the published text by 0.80 words on average,
and 0.83 on versions nobody has seen. Question 134 (Tom's car washes) comes out right as Tom (720) and wrong as Lena
(180): its working drops the "4 a month", a slip, not a memory.

```bash
pip install torch transformers numpy
curl -LO https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
python experiment.py --data test.jsonl --models hf        # 300 answers, about an hour on CPU
python probe.py --models hf                               # the memory probe (Qwen2.5-0.5B and GPT-2 large)
```

See `FINDINGS.md`, which also summarises Scale AI's GSM1k study (Zhang et al., NeurIPS 2024 Datasets & Benchmarks).
Data: GSM8K (Cobbe et al. 2021, MIT licence). Models: Qwen2.5-0.5B(-Instruct) (Apache 2.0), GPT-2 large (MIT).
Try: a bigger model, more questions, or changing only the numbers and keeping the names.
