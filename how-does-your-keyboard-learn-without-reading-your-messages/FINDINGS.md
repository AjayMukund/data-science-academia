# How does your keyboard learn from you without reading your messages? - findings (run 2026-12-30, our laptop)

`federated.py` -> `federated.json`. Simulated phones: 100 real writers of English sentences on Tatoeba (CC BY 2.0 FR), 200 sentences each. A small network suggests three next words; tested on 39,052 words by 20 other writers. Our simulation, not Google's keyboard.

- Untrained: the next word is among its three suggestions 0.1% of the time. One phone learning alone: **11%**.
- Lessons only (each round 20 phones train on their own text and send how the numbers moved; the average is applied): round 10 17%, 20 20%, 60 **21.5%**.
- All messages collected in one place: **22.6%**.
- After "thank you" it suggests "for"; after "how are", "you"; after "i want", "to".
- **Fair test, used in the script** (`own_typing.py` -> `own_typing.json`): each phone tested on 40 NEW sentences by its own owner, all 100 phones: alone **17.1%**, lessons shared **21.8%**, all collected **23.0%**. Sharing beats learning alone on 84 of 100 phones. (The 11% above is on strangers' typing, which is unfair to a phone that learned alone.)
- THE CATCH: from ONE phone's raw lesson you can read which words it typed: on average **424 of 424** listed words, no false ones, because a word's row in the table moves only if the word was used.
- Added up over 20 phones, the total shows 2,389 words and no hint of whose.

Outside: Google's keyboard has trained next-word prediction this way (Hard et al. 2018, arXiv 1811.03604); since 2023 it says its next-word models also carry differential privacy, i.e. deliberate noise, and it combines this with adding lessons up securely (Xu et al. 2023, arXiv 2305.18465). Suliman and Leith (2022, arXiv 2210.16947) rebuilt typed words from such lessons.
Limits: reads which words, not the order or the messages. Words outside the 3,000-word list count as misses.
