# The other queue (reel, 01-08) - simulated 2027-01-02
400,000 shoppers, three tills, tills busy 85% of the time, two minutes each on average. Everyone joins the shortest queue and stays in it.
- Exact: with K equal queues, yours is the quickest 1 time in K (3 tills: 1 in 3; 10 tills: 1 in 10).
- All three queues equal when you join: another till was faster **67 times in 100** (74,570 cases).
- Of the shoppers who had to wait, **46%** saw someone who came later start being served first. One shared line: 0, by construction.
- Average wait: separate queues **2.8 min**, one line **2.5 min**. Busier (92%) 5.8 v 5.4; quieter (75%) 1.4 v 1.2. The gain in time is small; the gain in fairness is total.
Limits: nobody swaps queues; "our shop" is a simulation and the script says so.
