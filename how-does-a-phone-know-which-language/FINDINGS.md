# Findings

- Right from the first word **62.5%**, two words **86.1%**, three **93.4%**, five 97.9%, eight **99.2%** (4,800 tests each).
- 'the' in English 154 per 10,000 chunks, Norwegian 0.4. 'sch' German 72, English 3.
- "jeg elsker deg" (Norwegian, I love you): Norwegian **99.5%**. 'deg' 12.5 per 10,000 in Norwegian, 0.3 in Danish (about 40 times).
- "jeg elsker dig" (Danish): Danish **62%**, Norwegian 38%. 'dig' is 14 in Danish and 10 in Norwegian, because of words like *veldig* (very).
- Three words: 316 mistakes, **110** between Danish and Norwegian (about a third).
- "ok": says Turkish, 87% sure. "hello" and "lol": Spanish.

Outside: Samsung researchers, arXiv 2101.03963: 38% of words wrongly autocorrected on a one-language keyboard are valid in another; they use letter chunks plus a second model. Apple (Machine Learning Research, 2019): counting alone falls short on 10 to 50 characters, so it uses a small neural network that reads the letters in order.
Limits: we don't know the exact recipe inside any given phone. Percentages of sureness are the counter's own.
