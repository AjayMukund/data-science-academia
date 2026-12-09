# When an AI says it's 95% sure, is it? Calibration, measured

Qwen2.5-0.5B-Instruct answers 600 Natural Questions Open questions, then says how sure it is (0-100). It says **95 on
577 of 600**, never below 85, and is right on **58** (9.7%), saying the same 95 whether right or wrong. The same
network before chat training (Qwen2.5-0.5B) has an inner probability for each answer that is close to honest: about
14% sure -> 16% right, 24% -> 26%, 35% -> 36% (ECE 3.1 points). "The Beatles" (wrong) and "Peace" (right) were both
said at 95%; inside, 0.5% and 47%.

```bash
pip install numpy torch transformers pyarrow
python experiment.py --n 600      # downloads both models and NQ-Open; about an hour on CPU
```

See `FINDINGS.md`. Data: Natural Questions Open (Google; CC BY-SA 3.0). Models: Qwen2.5-0.5B and -Instruct (Apache 2.0).
Try: a larger model, or ask for confidence before the answer instead of after.
