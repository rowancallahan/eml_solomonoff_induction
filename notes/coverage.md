# Do the stated intervals and probabilities hold?  560 open sets, 26 December (table: results/true_sampler/coverage.txt)
Marks were fixed before the run (theory.md). A first pass stopped in two of four workers: post.py failed where all parts of a mixture coincide and where a free constant sits on the edge of its range. Both repaired, everything run again. 24 sets had been seen while testing.

**Intervals of coefficients, block test1 (normal noise), share that holds the true value; error about .01**
| | g = N, 80 / 95% | prior on g | flat | averaged over found equations |
|---|---|---|---|---|
| (a) true equation given | .823 / .951 | .805 / .944 | .806 / .945 | - |
| (b) reported, terms right | .791 / .930 | .755 / .908 | .753 / .908 | .806 / .936 |
| (c) every reported equation | .745 / .883 | .713 / .858 | .711 / .858 | .766 / .898 |

- All marks on intervals MET, for all three priors.
- (b) and (c) are lower because the equation was chosen on the same data, and because small true terms that nobody can detect are missing from it.
- **g = N does best here**, better than the prior on g. The width problem at low noise exists but is small on these data: median 1.16 times the classical width at noise .1 (at most 2.05), .99 and .95 at .3 and 1. Its slightly wider intervals make up for part of the choice effect. That is luck of these data, not theory.
- Averaging over the found equations is the best statement after a choice.
- Other blocks, (c), g = N: breadth .706 / .822 (three quarters have other noise than assumed), dense .612 / .777 (many small effects, not our model). There the 95% interval holds the truth in about 8 of 10 cases only.
- Free constants: few (68 in (a)): .81 / .90 with errors .05 / .04. No fault shown, not much proved.

**Stated share of a term against how often it is true, test1**
| stated | .01-.2 | .2-.5 | .5-.8 | .8-.95 | .95-.99 | .99-1 |
|---|---|---|---|---|---|---|
| mean stated | .04 | .34 | .67 | .90 | .98 | .999 |
| true | .21 | .56 | .84 | .86 | .95 | .995 |
| mark (.05 or 2.6 errors) | FAILED | FAILED | FAILED | met | met | met |

- High shares can be trusted on test1. **Low and middle shares are too low:** the prior expects fewer terms than these truths have (up to 40), and many true terms are small. A share is a statement under OUR prior; these truths were not drawn from it.
- breadth: too HIGH in the upper bins (.89 stated, .69 true; .98 stated, .82 true). dense: nearly every term is true by construction.

Decided afterwards: g = N everywhere, the averaged interval printed beside, no recalibration of the shares; the printed text names the misses (95% intervals after a choice, both columns: 88-94% here, 78-84% on the two other blocks).

Limits: shares use at most the 400 best equations kept per set; the limit was reached in 151 sets, where the first one left out is at least 5.4 nats below the best. One set (830067) has no finite equation among those kept. A term counts as true only in the same form.
