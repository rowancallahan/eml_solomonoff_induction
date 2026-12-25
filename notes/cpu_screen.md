# A cheaper CPU version of the random-tree search (arm 2 of notes/gpu_pilot.md)
**Result, 25 December: NOT PASSED by the rule below, so the CPU version is dropped.** Quality in a tenth of the time: 14 of 20 (14 needed). Laws found: 5 (6 needed). Details at the end.
**Rule written on 25 December before any code of it existed.** Open laws only, no closed block. Development: the 20 laws of the pilot were picked partly because our search misses them, so counts of laws found here say nothing about laws in general.

## Why
In the pilot arm 2 (forests drawn from the prior, scored in batches) found 10 of 20 laws on an L4 and 6 of 20 on one CPU core, in 600 s each; the GPU scored about 41 times as many forests (1,329,000 against 32,300 a second). notes/gpu_pilot.md set the condition: go on without a GPU only if one core gets about ten times as fast.

## Idea
A forest is a set of 1 to 4 roots. Now every forest is drawn and computed anew. Instead: draw M single roots from the same prior, compute each column once, keep one of equal columns, and score **all pairs** from the matrix of their products, each also together with small sets of plain inputs. Every pair of independent draws is itself a draw from the prior, so M roots give about M^2 / 2 of them. They are not independent of each other: that is why the rule below does not count pairs.
Prior and evidence stay as they are; only the way to the candidates changes. The last step (exact scores, cleaning, finiteness) is that of the pilot.

## Rule: "ten times as fast" = the same quality in a tenth of the time
Old: arm 2 on one core, 600 s: 510 s of drawing, then the last step (rows cpu_arm2 of the pilot). New: **51 s of drawing**, then the same last step, one core, on this host, whose speed for the old arm is measured beside it.
Compared is the log posterior of the final answer, per law. Pass = both:
1. on at least 14 of the 20 laws the new answer is no more than 1 nat below the old one;
2. at least 6 laws found (within 1 nat of the truth), as many as the old one.

**If not passed, the CPU version is dropped**, with no second attempt at another design; what remains is the question for a GPU. Passed means only: worth a test as an extra start (arm 6) on fresh laws, with its own marks.
Free sizes (M, blocks, sets of inputs) are set by speed and memory on laws 850,300 and later that are not among the 20, never by which laws are found. One run on the 20 laws counts. Every variant is reported.

## Sizes, set before the run by speed and memory only (laws 850,300, 850,303, 850,306, 850,309; no equation or score looked at)
Half of the time for drawing, 20,000 roots per batch, table of 20,000 roots at 4 inputs (more with fewer inputs: the same work): half the cheapest, half the best alone. Plain inputs beside one or two roots: every set of at most two. First try 16,000 for all: finished early with few inputs, so the table now grows with the time.
81% of the first 25,000 drawn roots were repeats. In 51 s: about 1.5 million roots drawn, 115,000 to 204,000 different, **1.3 to 1.8 billion forests scored**.
Check: for 144 forests without free constants the exact score minus the screened one is 0.001 nats in the median, at least -.04; the largest, 3.6, is the discount for repeated parts, which the screen leaves out.
Not covered: forests of three or four roots that are no plain inputs (the old arm draws them, seldom).
**Speed of the host:** the old arm scores 45,000 to 47,000 forests a second here, against 32,300 where its rows were made, 1.4 times as fast. The counted run is 51 s, as the rule says; 36 s is run beside it, as a description: a tenth at equal speed.

## RESULT (one counted run; results/cpu_screen/)
| 20 open pilot laws | old CPU, 510 s of drawing | **new, 51 s** (counted) | new, 36 s (description) | GPU, 510 s |
|---|---|---|---|---|
| forests scored | 16 to 18 million | 980 to 1,990 million | 1,080 to 1,590 million | 600 to 690 million |
| not over 1 nat below the old answer | - | **14** (14 needed: met) | 15 | |
| laws found | 6 | **5** (6 needed: **not met**) | 4 | 10 |
| better / worse than the old one by over 1 nat | - | 11 / 6 | 12 / 5 | |
| found beyond our own search with restarts (arm 5) | 850034 850165 | 850007 850018 | 850007 | 850007 850018 850025 850034 850050 850165 |

- **Dropped, as the rule says, no second design.** It missed by one law; on 20 laws that is no proof that the version is worse than the old one, but the rule asked for proof that it is as good, and that is not there.
- **55 to 125 times as many forests did not bring more laws.** The pairs share their roots and most are poor; even with more forests than the GPU scored, it found half as many laws. So the number of forests was the wrong measure of what the GPU does better.
- Two of the three laws only the old one found (850019, 850165) are missed by 3 to 4 nats, with an equation close to the truth. Whether the last step or the table loses them I have not examined.
- Against our own search with restarts for 600 s the 51 s version is better by over 1 nat on 5 laws and worse on 12.
- The old rows come from other machines, 1.4 times slower for the old arm than this host. That favours the new version at 51 s; at 36 s, equal speed, it finds 4.
