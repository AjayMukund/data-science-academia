# "Oh great, another Monday": can AI hear sarcasm? Sentiment analysis, measured

The SST-2 DistilBERT review model calls "Oh great, another Monday." positive at 99.8%. On 40 sentence pairs we wrote
(the same praise word, once meant and once sarcastic, listed in `experiment.py`), 26 of 40 sarcastic lines come out
positive. A sarcasm model (all-MiniLM-L6-v2 embeddings + logistic regression) trained on the News Headlines sarcasm
dataset (Misra & Arora 2023) is right 77.7% of the time on 5,724 held-out headlines, but flags only 14 of our 40
sarcastic sentences, and scores the Monday line 8% sarcastic.

```bash
pip install torch transformers
curl -LO https://raw.githubusercontent.com/rishabhmisra/News-Headlines-Dataset-For-Sarcasm-Detection/master/Sarcasm_Headlines_Dataset.json
python experiment.py --data Sarcasm_Headlines_Dataset.json --models hf      # about 3 minutes on CPU
```

Models: distilbert-base-uncased-finetuned-sst-2-english (Apache 2.0), cardiffnlp/twitter-roberta-base-sentiment-latest
(CC BY 4.0), sentence-transformers/all-MiniLM-L6-v2 (Apache 2.0). See `FINDINGS.md`. Things to try: your own sarcastic
sentences; a large chat model asked directly; adding context (who said it, when).
