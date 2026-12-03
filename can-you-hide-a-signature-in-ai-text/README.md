# Can you hide a secret signature inside AI text? A green-list watermark, measured

The watermark from Kirchenbauer et al. (2023), "A Watermark for Large Language Models", on Qwen2.5-0.5B-Instruct:
before every word-piece, the previous piece and a secret key mark a quarter of the vocabulary green, and green pieces
get +2.0 on their score. A checker with the key counts green pieces. On the 50 topics of the AI-detector experiment
(`../can-a-computer-tell-if-ai-wrote-this`): 46 of 50 marked paragraphs caught, 0 of 50 Wikipedia openings and 0 of
50 unmarked AI paragraphs flagged. Reworded by the same model without the mark, 34 of 50 escape.

```bash
pip install torch==2.5.1 transformers==4.46.3
cd ../can-a-computer-tell-if-ai-wrote-this && python generate_ai.py --models hf && cd -   # the unmarked AI paragraphs
python experiment.py --models hf      # 150 generations, an hour or two on CPU
python pictures.py --models hf        # the Moon paragraphs, piece by piece, green or not
```

Model: Qwen/Qwen2.5-0.5B-Instruct (Apache 2.0, about 1 GB, downloaded into `hf/` on first run). Human text:
Wikipedia openings (CC BY-SA 4.0) in the AI-detector folder. See `FINDINGS.md`. Things to try: a smaller or bigger
bonus; longer texts; a stronger rewording model; editing by hand.
