# Does saying please make an AI better at maths? Prompt wording, measured

The same 100 GSM8K questions asked six ways (plain, polite, rude, with a $20 tip, "important to my career", and a
neutral "Hello." as a control) to Qwen2.5-0.5B-Instruct: **45, 42, 42, 42, 40 and 43 right**. No wording beats plain.
But please changed 21 results (9 fixed, 12 broken) and "Hello." changed 20: any change of words reshuffles about one
answer in five. In the rose-bush question (answer 600) every wording's working opens "The number of thorns on each rose
bush is"; the next token decides it: plain picks a space (23.6% vs a colon's 21.5%) and ends at 24, please picks the
colon (27.3% vs 23.4%) and works its way to 600.

```bash
pip install torch transformers numpy
# needs ../how-do-you-catch-an-ai-cheating-on-an-exam run first (its questions, prompt and plain answers)
python experiment.py --models hf     # 500 answers, about 2.5 hours on CPU
python branch.py --models hf         # the fork in the rose-bush answer
```

See `FINDINGS.md`. Data: GSM8K (Cobbe et al. 2021, MIT licence). Model: Qwen2.5-0.5B-Instruct (Apache 2.0).
Try: sampling instead of greedy, several paraphrases per question, or a bigger model.
