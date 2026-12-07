# Can a chatbot learn a new rule from a few examples? In-context learning, measured

Sort words into animals and foods. Qwen2.5-0.5B-Instruct sees k worked examples in the prompt, then a new word, and
answers in one word; its weights never change. With no examples, "cat" gets "dog" and "horse" gets "cannon". With the
real labels it is right **0% of the time with no examples, 20.8% with 1, 38.8% with 2, 84.2% with 4, 86.5% with 8 and
63.8% with 16** (400 answers each). With made-up labels (blicket, dax) and 16 examples it answers with one of them 96.0%
of the time, but animal words get blicket 101 times and dax 92: the format, not the rule. With the labels swapped
(4 examples) it gives the true group 54.5% of the time and follows our examples 11.8%.

```bash
pip install torch transformers
python experiment.py      # 7,200 answers, about 20 minutes on CPU
python demo.py            # the exact prompts in the video, seconds
```

See `FINDINGS.md`. Model: Qwen2.5-0.5B-Instruct (Apache 2.0). Wei et al. 2023 ("Larger language models do in-context
learning differently") found the biggest models can follow swapped labels. Try: a larger model, or 32 examples.
