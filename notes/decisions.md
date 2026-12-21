# Variants tried

**Owner's rule:** "pick the simpler more parsimonious model if you have a choice and they are highly similar, otherwise keep exploring a bit and write down results"

Base = graph-v2 code `fbadc8b` unless stated. "n/r" = not reported in the source. Lines are added lines, not net. Numbers are copied from the branch notes, except where the source column says otherwise.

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

Caveats: the noise surrogate gain is almost all on SRBench strict recovery, which is sensitive to float constants; nothing there has had a full-suite or holdout run. Differences of 1-2 runs in any row are within chain-seed noise (the neural-init A/A run shows that size).
