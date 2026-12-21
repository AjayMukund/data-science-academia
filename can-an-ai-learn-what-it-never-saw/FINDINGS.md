# Distillation on MNIST — findings (run 2026-12-21, CPU, our laptop)

Teacher 784-1200-1200-10 (2,395,210 params, dropout): 98.07% test (193 errors of 10,000).
Student 784-30-10. Soft labels: T = 4, alpha 0.9. Three runs per setting; test set 10,000.

| Train images | Student, hard labels | Student, teacher's soft labels |
|---|---|---|
| 60,000 | 96.79% | 96.13% |
| 5,000  | 92.11% | 93.04% |
| 1,000  | 88.52% | 87.25% |

Honest note: soft labels helped only at 5,000 (+0.9 pt); at 60,000 and 1,000 they were slightly worse.
Do NOT claim "distillation makes the student better" in general.

## The headline: a student that never saw a 3 (every 3 removed from its lessons)
49,378 training images, no threes. Test has 1,010 threes.

| Student | Threes right (of 1,010) | Other digits | All |
|---|---|---|---|
| Hard labels | 0 | 97.13% | 87.32% |
| Hard labels + best bias for "3" (9.5, chosen on held-out) | 1 | 97.09% | 87.29% |
| Soft labels from teacher | 354 (35%) | 96.25% | 90.07% |
| Soft labels + bias 4.75 for "3" (chosen on held-out images 55k-60k) | 844 (83.6%) | 94.86% | 93.72% |

Mechanism: the teacher's soft answers on 8s, 5s, 2s etc. carry "a bit like a 3", so the student
learns what a 3 looks like without ever being shown one. (Hinton, Vinyals, Dean 2015 ran the
same experiment: with the "3" bias raised, 133 errors on the 1,010 test threes, i.e. 877 right. Verify on the paper before quoting.)

## The hidden lesson: what the teacher says about digits that are NOT 3 (`soft_threes.py`, out/soft_threes.json)
Same teacher (same seed and code), softened at T = 4, over every training image except the 3s:

| digit | mean P("3") at T = 4 | share with P("3") > 5% |
|---|---|---|
| 8 | 5.5% | 49% |
| 5 | 4.8% | 32% |
| 9 | 4.0% | 25% |
| 7 | 3.8% | 27% |
| 2 | 3.2% | 22% |
| 0, 1, 4, 6 | under 1% | 0.5-2% |

A typical (median) 8, index 50762: 77% "8", 4.9% "3", 4.4% "2", 3.6% "5". A typical 5: 96% "5", 2.6% "3".
The most 3-like non-3 lesson is a "5" (index 43454) the teacher calls 60% "3" at T = 4 (99% at T = 1):
probably a badly written or mislabelled digit; don't use it on screen.
