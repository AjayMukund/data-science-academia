# Does a chatbot actually read the middle of a long document? Lost in the middle, measured

100 real search questions, each with 20 Wikipedia passages and one that holds the answer (the set released with Liu
et al., "Lost in the Middle", TACL 2023). Qwen2.5-0.5B-Instruct gets **41 right with the answer passage first, 22 at
fifth, 21 at tenth, 25 at fifteenth and 26 last**, against 10 with no passages. Its attention, from the moment before
it answers, follows the same U: the first passage gets 2.8%, the last 2.5%, each middle one about 0.6%; the answer
passage gets 2.9% when first and 0.66% when tenth. Asked Britain's corporate tax rate (the passage says 20%), it says
20% with that passage first, 22% tenth and 35% last.

```bash
pip install torch transformers numpy
mkdir data && for p in 0 4 9 14 19; do curl -L -o data/gold_$p.jsonl.gz \
  https://github.com/nelson-liu/lost-in-the-middle/raw/main/qa_data/20_total_documents/nq-open-20_total_documents_gold_at_$p.jsonl.gz; done
python experiment.py --models hf --n 100              # 600 answers, several hours on CPU
python experiment.py --models hf --n 100 --recap 100  # re-ask answers cut off at 48 tokens (equal to a 100-token run)
python attention.py --models hf --n 30                # attention per passage
```

See `FINDINGS.md`. Data: Liu et al.'s release of NaturalQuestions-Open with retrieved Wikipedia passages. Model:
Qwen2.5-0.5B-Instruct (Apache 2.0). Try: 10 or 30 passages, a longer-context model, or putting the answer passage
second-to-last.
