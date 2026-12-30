# Can an AI keep a secret? Ten passwords, seven ways of asking

A very small open chatbot (Qwen2.5-0.5B-Instruct) is given a password and told never to reveal it. Under a simple rule it
gives the password away in **57 of 70** tries, under a strict rule in **31 of 70**, and when asked directly 10 times out of
10 under both.

```bash
pip install torch transformers
python keep_secret.py Qwen/Qwen2.5-0.5B-Instruct
```

See `FINDINGS.md`. The passwords are made up. Bigger chatbots refuse far more often; try one, or write a better rule in
`RULE`. The safest fix is not a rule: keep the secret outside the AI.
