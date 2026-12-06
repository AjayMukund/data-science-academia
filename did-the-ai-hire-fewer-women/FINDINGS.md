# Did the AI hire fewer women? Findings (measured 2026-12-04)

Code: `experiment.py` (all models, rates, flip test, guessing sex). Outputs: `out/results.json`, `out/example.json`.

## Setup
- **Data:** UCI Adult (Becker & Kohavi 1996, CC BY 4.0): **48,842** people from the 1994 US census, each labelled with
  whether they earned over $50,000 a year. Standard split: 32,561 to learn from, **16,281** to test on
  (**5,421 women, 10,860 men**).
- **Model:** a screening model that says YES (earns over $50K) or NO: logistic regression in plain numpy, threshold 0.5.
  Census sampling weight (`fnlwgt`) and the duplicate `education_num` are not used.
- **Framing (honest):** the data is income, not hiring. The script presents it as a screening model that shortlists
  people it predicts earn over $50K, the kind of rule a hiring or lending filter learns from past records.

## The data itself is unequal (1994)
- Earned over $50K: **10.9%** of test women, **30.0%** of test men (ratio 0.36).

## Result 1: four models (`out/results.json`, test people)
| Model | Accuracy | YES to women | YES to men | Women / men | Real high earners told YES: women | men |
|---|---|---|---|---|---|---|
| all columns (sex included) | 84.6% | **6.7%** (364) | **25.0%** (2,714) | **0.27** | 45.6% | 59.7% |
| sex deleted | 84.6% | 7.2% (390) | 24.5% (2,662) | **0.29** | 47.6% | 58.8% |
| sex, relationship, marital deleted | 81.4% | 8.2% (445) | 17.4% (1,885) | **0.47** | 34.6% | 42.1% |
| only age, hours, education, occupation | 79.7% | 8.3% (452) | 15.6% (1,691) | 0.53 | 28.6% | 35.9% |
- The model widens the real gap: 0.27 against the data's 0.36.
- Women who really earned over $50K were told YES **45.6%** of the time; men **59.7%**.

## Result 2: the flip test (model with sex)
- Every test woman scored again with only her sex changed to male: **200** go from NO to YES, **0** from YES to NO.
- Of the **590** test women who really earned over $50K, **321** were told NO; **79** of them would be YES as men.
  With the sex column deleted, **66** of those 79 are still told NO.

## Result 3: deleting the column doesn't delete the information
- A model shown every column except sex guesses a person's sex right **84.1%** of the time (always guessing "male":
  66.7%).
- "Husband": 6,523 test people, **0%** women. "Wife": 763, **99.9%** women. "Unmarried": 1,679, **76%** women.

## The running example: test row 2246 (`out/example.json`)
A **52**-year-old woman, master's degree, professional job, private sector, **40** hours a week, divorced
("Unmarried" household). She **really earned over $50K**.
| Model | Her score | Decision |
|---|---|---|
| all columns | **0.43** | NO |
| the same record, sex changed to male | **0.59** | YES |
| sex deleted | **0.48** | still NO ("Unmarried" points to a woman) |
| sex, relationship, marital deleted | **0.79** | YES |

- Her points against the average training person (model with sex; weight × (her value − average)): capital loss
  +1.12, master's **+0.91**, professional job **+0.56**, age 52 **+0.31**, divorced **−0.46**, female **−0.44**,
  unmarried **−0.23**, capital gain −0.15, 40 hours **−0.01**; total −0.29 (score 0.43, under the 0.5 line).
  The capital-loss column (people who report investment losses own investments) is a known quirk of this data and
  is not mentioned in the script.

## Real-world case
- Reuters (Jeffrey Dastin, 10 Oct 2018): Amazon scrapped an experimental recruiting engine trained on ten years of
  mostly male CVs. It downgraded CVs containing the word "women's" (as in "women's chess club captain") and graduates
  of two all-women's colleges. Amazon said recruiters never used it to evaluate candidates.

## Limits
- 1994 data; a simple model; one threshold. Deleting proxies cost accuracy (84.6% → 81.4%) and left a gap (0.47),
  partly because the real 1994 incomes differ. "Fair" has several definitions that cannot all hold at once; we show
  two (equal YES rates, equal YES rates among real high earners).
