# Idea C2: Good-Turing deflation of the structure mass. Result: do not adopt

Branch `unseen-mass`, from graph-v2 05194ce, `graph_eml.py` unchanged. Citation keys: `notes/ideas.bib` on branch `ideas`.
Idea: `mass` normalises over scored states, so a truth that was never scored has mass 0. Estimate the unseen mass U as the share of visits to structures seen once
\cite{good1953population} (its DOI is flagged unverified in the bib) and report merged mass x (1 - U); the model-space version is \cite{clyde2011bas}. ZS = Zellner-Siow mixture of g \cite{liang2008mixtures}.

**Verdict.** The deflation lowers right answers almost as much as wrong ones. On classic it makes Brier and ECE worse at g = N and does not improve them at ZS. It does clear the ZS top bin
(0.93 -> 0.99 recovered), but by emptying it: 142 -> 69 runs. Merged mass alone stays the recommendation.

## Setup
Both estimators were committed before any run (0-parameter except the thinning). Second half of each cold chain, structures merged (snapped + free forms).
GT sweep: visits pooled over the 4 chains, every 5th sweep, U = structures seen once / visits. GT chain: a chain is the unit, U = structures seen by one chain only / (chain, structure) pairs.
The saved calibration runs hold no visit counts, so everything was rerun with the current headline driver `fast()`: all 240 classic runs (40 laws x 2 noise levels x 3 seeds) and 40 rand-bench
DEV draws (seeds 50000-50039), each at g = N and ZS. No VAL, no holdout. Numbers therefore differ slightly from structure_mass.md (older v2 code).

## Classic, 240 runs per evidence, none failed
| evidence | mass | mean | recovered | Brier | Brier - merged [90% bootstrap over laws] | ECE | bin >= .95: reported -> recovered (runs) |
|---|---|---|---|---|---|---|---|
| g = N | state | .786 | .883 | .138 | +.018 [+.007, +.030] | .173 | .976 -> .990 (97) |
| g = N | merged | .813 | .883 | **.121** | | **.138** | .976 -> .990 (101) |
| g = N | merged + GT sweep | .678 | .883 | .154 | +.034 [+.002, +.061] | .205 | .978 -> 1.000 (35) |
| g = N | merged + GT chain | .408 | .883 | .354 | +.233 [+.155, +.312] | .475 | .982 -> 1.000 (21) |
| ZS | state | .846 | .887 | .118 | +.017 [+.006, +.028] | .136 | .988 -> .926 (121) |
| ZS | merged | .890 | .887 | **.101** | | **.090** | .987 -> .930 (142) |
| ZS | merged + GT sweep | .793 | .887 | .110 | +.010 [-.016, +.031] | .096 | .987 -> .986 (69) |
| ZS | merged + GT chain | .545 | .887 | .238 | +.138 [+.061, +.210] | .343 | .989 -> 1.000 (54) |

The same 142 ZS runs with merged mass >= .95 (recovered .930): reported .987 merged, .896 after GT sweep, .627 after GT chain. The deflation overshoots.

## 40 DEV draws (29 usable per evidence)
11 per evidence failed: 9 hit the 120 s limit, 1 ran out of memory, 1 hit the known empty-path crash in `run()`. These are the large problems, so this table is not a fair sample.
| evidence | mass | recovered | Brier | Brier - merged [90%] | ECE | bin >= .95 (runs) |
|---|---|---|---|---|---|---|
| g = N | state | .517 | .245 | -.003 [-.008, -.000] | .239 | .979 -> .889 (9) |
| g = N | merged | .517 | .248 | | .241 | .979 -> .889 (9) |
| g = N | merged + GT sweep | .517 | .213 | -.035 [-.080, +.007] | .159 | .979 -> 1.000 (5) |
| g = N | merged + GT chain | .517 | .239 | -.008 [-.114, +.104] | .159 | .980 -> 1.000 (3) |
| ZS | state | .552 | .281 | -.011 [-.029, -.000] | .234 | .992 -> .875 (8) |
| ZS | merged | .552 | .292 | | .241 | .992 -> .875 (8) |
| ZS | merged + GT sweep | .552 | .252 | -.040 [-.087, +.002] | .159 | .993 -> 1.000 (5) |
| ZS | merged + GT chain | .552 | .248 | -.043 [-.147, +.071] | .221 | .994 -> 1.000 (4) |

Here GT sweep points the right way, since every mass is over-confident on these draws, but every interval against merged includes 0. ZS does not apply to Poisson fits (they keep the g = N charge).

## Why it fails
- Good-Turing needs roughly independent draws. The four chains often stay in different structures for the whole second half, even when the answer is right: U chain averages .33 on correct ZS
  top-bin runs. It measures poor mixing, which correct runs share.
- The chains wander over near-equivalent competitors that already have scored, tiny mass. Those visits count as unseen mass although the exact scores say otherwise.

## Exploratory (added after seeing the results)
U ranks wrong answers better than the mass does. AUC for "recovered" on classic: g = N merged mass .71, -U chain .77, share of visits to the reported structure .79; ZS .71, .82, .81.
Among ZS runs with merged mass >= .95: .72, .94, .87, but that rests on 10 failures from 4 laws (Planck 4, relativistic 3, Bateman 2, competitive inhibition 1).
So chain disagreement is a candidate warning flag printed next to the mass, not a multiplier. Plain visit share does about as well as Good-Turing overall. It needs a fresh test before any use.

## Commands
    python unseen_mass.py run zs classic 0 1 > results/unseen_zs_classic.jsonl;  python unseen_mass.py report;  python unseen_mass.py flag
