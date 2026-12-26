# Part 3: the full program against my own posterior
160 simulated sets (seeds 7410000-7410159), marks: part3_marks.md, committed before. Table and every miss: part3.txt; rows: full.jsonl; misses scored again: set8.py.

| mark | result | |
|---|---|---|
| M1 value of plain linear equations within 1e-6 nats | largest difference 2.7e-10 | met |
| M2 best equation of the union reported by the search in >= 90% | 157 of 160 (98%) | met |
| M3 true = (1 - m) stated, to .001 | 83 sets, largest .0001 | met |
| M4 stated - true <= .05 in >= 80%, median m <= .03 | 67 of 80 (84%), median m .011 | met |
| M5 with constants / exp (no mark) | within .05: 28 / 37 of 40; largest gap .22 / .18 | |
| M6 reported against highest score (no mark) | rounding never changed the function; intercept dropped in 3 sets | |
| M7 counted twice above .01 | **62 of 160 sets** | finding |

**What the marks hide**
1. **Set 8: missed by 10.5 nats.** Truth cos(exp x2) + x2 + 1/exp(x1), 30 rows. Reported exp(a + b x1), stated share .47; x1 + x2 + cos(exp x2) is 10.55 nats better by the program's own score (share of the reported one .00001), finite on the box, never scored, with three search seeds. Only 30 equations were scored. Each term alone is weak, so no step led there. The page says "not guaranteed"; it does not say that the stated share can then be off by a factor of 10^4.
2. The other two misses (.51 and 1.66 nats) are eml(x1, x1) and eml(x1, x5) with 5 inputs: words that are not in the search's list at more than 4 inputs. With another seed set 13 was found.
3. **Shares are stated too high, never too low:** mean stated .70, true .67; 90% of the gaps below .08, largest .68. That follows from the page's theorem (never scored equations take nothing), and "about right" on the page (cases 1, 2, 5, 6) is the good side: 13 of 80 linear sets are off by more than .05.
4. **"No term" is counted twice:** best in 31 sets, and there the duplicate holds a median .24 of the size of the deduplicated total, so the program prints about .77 where one equation has .96. In the other 129 sets it is above .01 in 31, at most .12.

Limits: my list holds sums of up to 2 (cheap ones: 3) terms, so "true" is an upper limit; prices are the code's; normal noise only.

**Verdict of parts 1 to 3.** For normal noise the program infers the theory it states: prior and evidence agree to rounding error for equations without a constant, and the shares are the renormalised posterior on the scored set to .0001. It departs from the page, or departed before the page was corrected, at: "no term" twice; equations refused with probability 0 although a fit exists (negative mean; flat corner with constants); pure networks evaluated in real numbers. What is weak is not the theory but the scored set: 3 of 160 best equations missed, one of them by 10.5 nats with a stated share of .47.
