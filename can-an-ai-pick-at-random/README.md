# Can an AI pick at random? A ten-ticket raffle

We asked a small chatbot (Qwen2.5-0.5B-Instruct) to draw one of ten raffle tickets. In 1,000 draws ticket 1 won **861**
times and ticket 10 won **2**. Python's `random.randint` gave every ticket between **89 and 110** wins.

```bash
pip install torch transformers
python draws.py        # exact chances, 1,000 draws, ten draws in one chat, and the code it writes -> draws.json
python defaults.py     # the same questions with the settings the chatbot ships with
```

A chatbot gives every possible next word a chance and draws from those chances, so `draws.py` reads the chances out and
draws from them: the same experiment as asking 1,000 times in fresh chats. See `FINDINGS.md`.
Try: your own wording in `draws_prompts.py`, or another model.
