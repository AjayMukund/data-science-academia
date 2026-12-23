# Can an AI check its own work? Self-correction, measured

Qwen2.5-0.5B-Instruct solves 150 school maths problems (GSM8K), then reviews its own answers with no hint about whether
they were right, then judges its own solutions in a fresh chat.

- **Right before the review: 73. After: 68.** It fixed 2 of 77 wrong answers and broke 7 of 73 right ones.
- **149 of 150** reviews open with "I apologize", all 73 of the right answers included.
- "Is this solution correct?" **Yes, 147 of 150**, and to 74 of its 77 wrong solutions.

```bash
pip install torch transformers
python experiment.py      # about 4 to 5 hours on CPU (--n 20 for a quick look), writes out/results.json
python audit.py           # every fixed or broken answer, to read for yourself
```

After Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet" (ICLR 2024). One small model, one prompt and
small counts: see `FINDINGS.md`. Try: a softer review prompt, or telling it which answers were wrong.
