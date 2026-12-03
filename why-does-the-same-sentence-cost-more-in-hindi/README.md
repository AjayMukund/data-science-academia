# Why does the same sentence cost more in Hindi? Tokens across languages, measured

FLORES-200 devtest (NLLB Team 2022, CC BY-SA 4.0): 1,012 sentences professionally translated into English, Hindi,
Bengali and Tamil, counted with four tokenizers. GPT-4's cl100k_base needs 4.76x the tokens of English for Hindi,
5.80x for Bengali, 7.64x for Tamil; GPT-2 needed 15.54x for Tamil; GPT-4o's o200k_base brings Hindi to 1.57x.
"Some festivals have special camping areas for families with young children." is 12 GPT-4 tokens in English and 95 in
Hindi, 26 with GPT-4o.

```bash
pip install tiktoken transformers
curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz && tar xzf flores200_dataset.tar.gz
python experiment.py --flores flores200_dataset --models hf --example 796
```

See `FINDINGS.md`, including what this does not show (no prices; answer quality not measured). Things to try: your own
language; your own text; other tokenizers.
