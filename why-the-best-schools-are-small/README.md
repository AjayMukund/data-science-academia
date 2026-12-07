# Why are the best schools so small? 15,074 English primary schools, measured

In England's 2024 key stage 2 results, **53** mainstream primary schools got every pupil to the expected standard in reading, writing and maths. Their median cohort was **11** pupils, against **33** for all schools. The bottom is small too: of the **168** schools where 20% or fewer met the standard, half had 15 pupils or fewer. The spread of scores is **23.0** points for schools with 1-10 pupils and **12.8** for 91 or more, and of the **29** schools at 100% in 2023, **3** did it again in 2024. Tiny schools also average lower (54.4% against 62.1%), so size is not only noise; but the extremes of a league table are mostly small samples.

```bash
pip install numpy
python experiment.py      # downloads two Department for Education CSVs (~190 MB) into download/ once, writes results.json
```

See `FINDINGS.md`. Data: Department for Education, Key stage 2 attainment, school-level data 2022/23-2023/24 (Open Government Licence v3.0). Mainstream schools only; no school is named in the outputs. Try: the higher standard, or one subject at a time, and see if the funnel holds.
