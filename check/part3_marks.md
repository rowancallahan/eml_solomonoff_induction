# Part 3: marks, fixed and committed before any run of check/full.py
160 simulated sets, seeds 7410000-7410159, normal noise, four groups of 40 (2 inputs; 5 inputs; 1 input with constants in the space; exp output), 30 to 200 rows, truths of 0 to 3 random cheap terms.
Reference: my own list (all sums of up to 2 terms of my pool, 3 terms of its 110 cheapest; exp output: up to 2 of the 24 cheapest; one free constant in group const), prior by the page's rules with the code's prices, evidence by blind.py, PLUS the equations the program found outside my list at the program's score. "True share" = share in that union; so it is an upper limit of the exact share.
Not independent: prices of the code; pointers and values of the equations only the program scored. No Cauchy prior: the target is the page's score, not reference.py.

| | statement of the page | mark |
|---|---|---|
| M1 | evidence and prior are the stated formulas | plain linear equations within 9 nats of the best: my value and the program's differ by at most 1e-6 nats, in every set |
| M2 | "not guaranteed that the best equation was found" (page: 7 of 8) | highest-scoring equation of the program is the best of the union in at least 90% of the sets; every failure listed with its gap in nats |
| M3 | stated share is wrong only by the missing mass m and the errors e | plain linear best equation: true = (1 - m) stated to .001, in every set where no value differs |
| M4 | shares close when only linear terms matter (page: cases 1, 2, 5, 6 within .02; m .01 to .03) | groups two and five: stated - true at most .05 in at least 80% of the sets; median m at most .03 |
| M5 | groups const and exp: page promises nothing | reported without a mark |
| M6 | the reported equation is the one with the highest score | how often polish or the intercept test changes it: reported without a mark |
| M7 | one equation is one hypothesis | probability counted twice for the same function (constant-free forms): reported; above .01 in any set = a finding |
A set that stops with an error is a finding, not dropped.

Before the run (instrument only, marks unchanged): W0 taken exactly; `eml` and x + x added to my words; M1 compares equations written in the same form, other forms are listed (`worst`). Trial seeds 7490000-7490003, and by mistake 7510000-7510003, outside my range (not sealed); none counts.
