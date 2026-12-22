# Variants tried

**Owner's rule:** "pick the simpler more parsimonious model if you have a choice and they are highly similar, otherwise keep exploring a bit and write down results"

Base = graph-v2 code `fbadc8b` unless stated. "n/r" = not reported in the source. Lines are added lines, not net. Numbers are copied from the branch notes, except where the source column says otherwise.

## New function forms, classic conditions (rand-bench-2 `48f8bbb`, notes 1b)
The direct test of tuning on the classic list: forms not in it, written before any run, same conditions (N = 300, 1% and 5% noise, 3 seeds). 35 forms are used; five of the 40 are dropped for holdout overlap and are not shown. Recomputed here from `results/new_forms_diag.jsonl` and `results/classic_diag.jsonl`.

| list | forms | runs | strict | 1% noise | 5% noise | search misses | prior | likelihood | criterion |
|---|---|---|---|---|---|---|---|---|---|
| classic | 40 | 240 | 209 (87%) | 107/120 | 102/120 | 7 | 16 | 8 | 0 |
| new forms | 35 | 210 | 163 (78%) | 85/105 | 78/105 | 35 | 10 | 1 | 1 |

The change is in the kind of miss: search misses go from 7 to 35, i.e. the truth has the higher posterior and v2 does not find it. That is consistent with the search (moves, starts, pool, stopping) being tuned on the classic list. Caveats: the forms were chosen by the same agent that ran the test; the note's p-values include the dropped forms, so they are not quoted.

## Fair added linear term (notes 1c)
law + b x1 with sd(b x1) = sd(law), noise 5% of the law, 40 laws x 3 seeds; **102/120 without the term, 47/120 with it** (55 lost, 0 gained).

| | n | without | with | search | prior | likelihood |
|---|---|---|---|---|---|---|
| all | 120 | 102 | 47 | 32 | 9 | 32 |
| law's nonlinear part / noise sd < 1 | 12 | 12 | 1 | 2 | 2 | 7 |
| 1-3 | 36 | 29 | 11 | 8 | 5 | 12 |
| >= 3 | 72 | 61 | 35 | 22 | 2 | 13 |

By the MAP without the term: exp top 44 -> 10 (20 search, 1 prior, 13 likelihood); linear top 58 -> 37 (7, 5, 9). The exp top is what breaks (split chosen after the run). **The older "+1.5 x1" result (34 -> 11 of 40) is confounded** and exaggerated the loss: the term's size relative to the law was not controlled.

## SRBench, noise 0, longer budget (srbench `d1d6742`)
54 problems, seed 0, strict SRBench check.

| method | budget | strict | clean | R2 > .999 |
|---|---|---|---|---|
| graph-v2 (`v2b`) | mixed, see below | 33 within 600 s; 34 with one run at 1800 s | 33 (mixed row) | 48 (mixed row) |
| BMS | 600 s on all 54 | 20 | 23 | 40 |
| Operon | 600 s on all 54 (stops itself at ~200 s) | 14 | 21 | 31 |

**v2's row is assembled, not one run:** the 19 solved at 120 s are assumed to stay solved, the other 35 were rerun at 600 s, and 3 of those at 1800 s (one solved, at 1254 s). v2 was never run at 600 s on all 54. One seed, one noise level.

## Candidates, none merged into graph-v2

**The fixed suites are development sets.** Every method choice was made while looking at them, so a candidate's gain on a suite it was built from is in-sample and says nothing about new data. No candidate here has a holdout result; VAL seeds were not read for this report.

| candidate | branch / commit | gained / lost vs fbadc8b | lines | status |
|---|---|---|---|---|
| search c5 | search b27c4a0 | full suites (sanity, odd, poisson, wide, classic): 15 / 3; built from a 17-run miss suite drawn from these suites (in-sample) | `graph_eml.py` 401 -> 420 | not merged |
| speed | speed 9cc5312 | SRBench 54 exact 18 -> 25 (8 / 1), from fewer 120 s caps; chain-seed check (7 problems x 5 seeds) 30/35 -> 25/35, due to the LM chunk restarts | 499 total (fbadc8b 500) | **not eligible** (recovery gets worse); a safe version is in progress (coordinator) |
| zs-codes: merged mass only | zs-codes 15a212f | surrogate only: 0 / 0 (sanity 80, classic-60, rand-40); reporting change | n/r | not merged |
| zs-codes: merged + Zellner-Siow | zs-codes 15a212f | surrogate: 3 / 1 (classic +1, random +2, sanity -1); full-suite `zsm_*` rows named in the note are not pushed | n/r | not merged |
| zs-codes: merged + exact codes | zs-codes 15a212f | surrogate: 0 / 3 (classic -1, random -2) | n/r | not merged |
| zs-codes: merged + ZS + codes | zs-codes 15a212f | surrogate: 0 / 1 (sanity -1); earlier full suites 9 / 10 | +83 (583) | not merged |
| noise ebsnapP | noise e3c10cf | SRBench 54 x 2: 24 -> 42 of 108 (19 / 1); autofe SNR 10: 44 -> 36 of 60 (computed here against `v2_autofe200`; the coordinator reports 40 -> 36 and Brier .314 -> .348, which I could not reproduce from pushed files) | n/r | replaced by ebsnapS |
| noise ebsnapS | noise-ebsnapS 96e1ff1 | structure and masses from the g = N search, EB g only for snaps; no results yet | n/r | running |

Gained / lost for noise is computed here from `results/noise_*_{base,ebsnapP}.jsonl`, for speed SRBench from `results/speed/srb54_*.jsonl`; the rest is from the branch notes. zs-codes counts are net per suite, so run-level flips may be larger.

## All variants tried

Older log. Where a status or number here differs from the candidates table above (search, noise, speed, zs-codes), the table above is newer.

| variant | branch / commit | recovery vs base | calibration | time | lines added | decision | reason | source |
|---|---|---|---|---|---|---|---|---|
| Zellner-Siow evidence + exact constant codes | zs-codes 24801b7 | 505 vs 506 over 9 suites (9 gained, 10 lost); sanity 79/80 vs 80/80 | classic Brier .138 -> .115, ECE .173 -> .098; top bin worse (.99 reported, .93 recovered) | median s/run mixed: classic 20.4 -> 17.4, odd 38.5 -> 48.5 | +83 (583 vs 500 line budget) | not promoted | recovery a wash, loses a must-pass sanity run, over budget | `notes/zs_codes.md` |
| Neural first guess (starts, pool, proposal tilt) | neural-init d46d7f9 | strict random/40, classic/20: 15, 19 vs 15, 20 (same code, other chain seed: 14, 19) | n/r | 11.0 -> 10.2 s to within .5 nat | `neural_net.py` 64, `neural_hook.py` 32, `prior_data.py` 82; `graph_eml.py` +14 -7 | not promoted | inside A/A noise; only 2/38 random draws are search misses | `notes/neural_init.md` |
| Smaller (depth-1) library, with or without net | neural-init d46d7f9 | loses recoveries (with net: 14, 16; without: 14, 18) | n/r | 11.0 -> 3.8 s with net, 5.7 s without | (flag) | not promoted | speed bought with recovery | `notes/neural_init.md` |
| Rao-Blackwellised masses (`rb.py`) | infer-rb 0d823d8 | same MAP (post-processing) | classic Brier .212 vs .121 for the current cache mass; better than visit counts on the tiny exact set | +0.7 s median (max 88 s) | 42 (`graph_eml.py` unchanged) | optional, not in headline | chains stop before mixing, so RB inherits the bias | `notes/infer_rb.md` |
| NumPyro NUTS on constants of a fixed structure | infer-rb 0d823d8 | n/a | same 90% coverage as Laplace (sd ratio 1.00) | 3 s vs 0.01 s | `numpyro_cmp.py` 61 | rejected | no gain, ~100-300x slower | `notes/infer_rb.md` |
| SVI (alone, or as MCMC init) | graph-svi ee10527 | sanity 17/24 alone, 23/24 as init, vs MCMC 24/24; classics 1/5, 3/5, vs 3/5 | n/r | 10-25x MCMC | `bench_svi.py` 119, `svi_graph.py` +36 -32 | rejected at small p | never beat MCMC where MCMC runs. Large p (>= 1e4) is untested for MCMC and SVI misses true inputs there; nonlinear large-p not tested | `notes/svi_graph.md` |
| search: pt1, deepbi, trig | search f6ae5d0 | n/r | n/r | n/r | n/r | dropped | per coordinator; no pushed note or results on the branch | coordinator message |
| search: pair lookahead, drop-a-root polish | search 01ceee6 | n/r | n/r | n/r | (removed) | dropped | "no effect once the pilot is in" (commit message) | commit message |
| search: flip, logprod, polish, pilot, image check (c1-c4) | search f6ae5d0 | n/r | n/r | n/r | `graph_eml.py` +26 -8 (all together) | **open** | still being tested; `notes/search.md` not pushed yet. Note: the commit log says the drop-a-root polish is already removed, the coordinator lists "polish" as open | coordinator message, commits |
| noise: ebsnap | noise 00e9062 | surrogate 43/88 vs 34/88 (SRBench 11/14 vs 1/14, random 11/30 vs 12/30, sanity 16/16 both) | n/r | 12.3 vs 13.7 s median | `noise_bench.py` 96, `bench_unified.py` +4 -3 (all noise variants) | **open** | still being tested | computed here from `results/noise_sur_*.jsonl`; no note yet |
| noise: ebsnap3 | noise 00e9062 | surrogate 41/88 vs 34/88 | n/r | 11.9 vs 13.7 s | as above | **open** | still being tested | computed here |
| noise: ebsnapL | noise 00e9062 | surrogate 44/87 vs 34/88 (one run missing) | n/r | 14.1 vs 13.7 s | as above | **open** | still being tested | computed here |
| E1 interval box filter (`box_filter.py`) | infer-rb 68e1323 | posterior and search unchanged; uncapped rule rejects 1/60 true structures on classic+rand (a real Doppler pole per suite, 1/20 and 1/40), 10 sd cap rejects 20/60 | n/r | median < 1 ms, max 0.3 s added | 23, separate file (`graph_eml.py` unchanged) | not adopted; optional warning only | uncapped rule catches 1 of 3 real-data blow-ups (yacht, still R2 -0.86); 10 sd cap rejects 20/60 true structures. cap1000 is **post hoc** | `notes/box_filter.md` |
| speed combo (fitfast + libmemo + rows) | speed 276f0a6 | surrogate: SRBench-12 capped 4 -> 0, solved 2 -> 7 vs the budget base; sanity 80/80 same MAPs; rand DEV strict 10 vs 11, numeric 17 vs 18 | n/r | median 58.0 -> 52.5 s (SRBench-12); rand common draws 1221 -> 1067 s | `graph_eml.py` + `bench_unified.py` = 499 lines total | **open** | pending same-machine SRBench reruns, ablation and full suites | `notes/speed.md` |
| C2 Good-Turing deflation of structure mass | unseen-mass d8beb6a | same MAP (reporting only) | classic g=N Brier .121 -> .154, ECE .138 -> .205 (visit-pooled form; chain form .354); ZS Brier .101 -> .110 | n/r | `unseen_mass.py` 56 (`graph_eml.py` unchanged) | not adopted | worse at g=N; it measures chain mixing, not missing mass | `notes/unseen_mass.md` |
| merged structure mass at g=N (snapped + free forms) | unseen-mass d8beb6a | unchanged | classic Brier .138 -> .121, ECE .173 -> .138 | n/r | n/r (minimal commit pending from graph-v2) | **open**, recommended | reporting only; needs the graph-v2 commit, then the owner's approval | `notes/unseen_mass.md` |

Caveats: the noise surrogate gain is almost all on SRBench strict recovery, which is sensitive to float constants; nothing there has had a full-suite or holdout run. Differences of 1-2 runs in any row are within chain-seed noise (the neural-init A/A run shows that size).

## Losers logged by the speed branch (`notes/speed.md` section 2)

| tried | why dropped |
|---|---|
| two-strike rank rule | slower, same losses |
| stop an LM chunk that gains < 1e-3 or 1e-2 nats | no gain |
| max_nfev 10 (len(v)+1) without chunks | unconverged scores: 11-29 % of fits worse |
| variable projection (Kaufman) | many fits lost or worse by > 1 nat |
| shared memo of sub-tree variants across trees | 15 % for 4 lines |
| ftol 1e-6 on top of fitfast | worse by > .01 nats in 2-10 % of fits |
| chunks of 5 instead of 10 | no gain over 10 |
| stop the 4 starts once two agree (`starts`) | neutral and it changes the target: not adopted |

The empty-greedy-path crash (p > 12, stage 2; reported by neural-init and box_filter) is fixed in graph-v2 `7f6ec0d`.
