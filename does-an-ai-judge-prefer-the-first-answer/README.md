# Does an AI judge prefer whichever answer comes first? Position bias, measured

Qwen2.5-0.5B-Instruct judges 300 MT-Bench pairs (two real chatbot answers, expert human verdicts), every pair in both
orders. It picks whichever answer is shown first in **600 of 600** verdicts, is consistent across the swap on **0 of
300**, gives the first answer 96% on average, and agrees with the experts 50% of the time. Question 112: the wrong
"$16,000" shown first gets 98.1%; swapped, the right "$12,000" shown first gets 99.6%. For comparison, Zheng et al.
(2023, Table 2) report first-position bias of 75% for Claude-v1, 50% for GPT-3.5 and 30% for GPT-4.

```bash
pip install numpy torch transformers pyarrow
python experiment.py --n 300      # downloads the judge and the dataset; about 30 minutes on CPU
```

See `FINDINGS.md`. Data: MT-Bench human judgments (lmsys, CC BY 4.0). Judge: Qwen2.5-0.5B-Instruct (Apache 2.0).
Try: `--model Qwen/Qwen2.5-1.5B-Instruct`, or ask the judge to reason before its letter.
