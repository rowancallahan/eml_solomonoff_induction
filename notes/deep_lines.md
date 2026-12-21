# Do the deep moves earn their lines? (fast-path, merged with graph-v2 c0bf407)

The fast path is the same in every column; "deep" means `deep_moves.MOVES` in its expanded phase (weights deep .04, deep2 .08, factor .04 next to v2's moves).
Files: `results/fast_classic.jsonl` (no deep), `results/fast_deep.jsonl` (all three), `results/fast_hard_{deeponly,nofactor}.jsonl` (ablations, 7 hard targets).
Commands: `python bench_unified.py classic`, `python bench_fast.py deep`, `DEEPW=.04,0,0 python bench_fast.py hard`.
Times are wall seconds for both noise fits, median, with 4-6 processes sharing 4 cores.

## Full classic suite (240 runs)

| | generating noise | domain rule | median s | total s |
|---|---|---|---|---|
| no deep | 207/240 | 206/240 | 11.6 | 3617 |
| deep + deep2 + factor | **211/240** | **209/240** | 17.5 | 5610 (+55%) |

Run-by-run differences (11 runs; first pair of columns: generating noise, second: domain rule):
- **Gained with deep (7 runs)**: relativistic 1% s0, Planck 1% s0, competitive inhibition 1% s0, 1% s1 and 5% s1, Doppler 5% s2 (gen + rule), and projectile 1% s2 (rule only).
- **Lost with deep (4 runs)**: Haldane 1% s2 and logistic 5% s0 (gen + rule); centripetal 1% s0 and 1% s1 (rule only: the lognormal fit won the evidence comparison).
  These are search noise in both directions. The chains do not converge on these targets in 40 sweeps, so a different move mix lands in a different mode.

## Which move does the work (7 hard targets x 6 runs)

| moves in the expanded phase | recovered | relativistic | Planck | Bateman | competitive | Haldane | damped | distance | median s |
|---|---|---|---|---|---|---|---|---|---|
| v2 only | 13/42 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | 10.8 |
| + deep | 16/42 | 1 | 0 | 0 | 3 | 0 | 6 | 6 | 14.4 |
| + deep + deep2 | 17/42 | 1 | 0 | 0 | 3 | 1 | 6 | 6 | 22.7 |
| + deep + deep2 + factor | 17/42 | 1 | 1 | 0 | 3 | 0 | 6 | 6 | 23.1 |

Gap suite (`bench_fast.py gap`, the 9 search misses of graph-ablation's score_gap_other.md): 0/9 without the deep moves, 4/9 with all three
(G m1 m2 (1/r1 - 1/r2) 3/3, Doppler 1/1). Ablations were not run on these 9.

## Recovery per line

The move code in deep_moves.py is 115 lines (29-143).
- **deep** is the shared core: contexts / table / fast scores / label weights / reverse probabilities / walk, ~90 lines. It gives +3/42 on the hard
  targets (+33% time) and most of the +4 on full classic: every gained run accepted ≥ 2 deep proposals. That is about 1 recovered run per 20-30 lines,
  the only part that clearly pays.
- **deep2** is ~8 more lines (the n = 2 path and the product/log-form opening, `pair`). It gives +1/42 (Haldane, a target that also flips the other way)
  and costs +60% time. Not shown to pay.
- **factor** is ~19 lines (`factors`, `product`, `partner`, `factor`). Net 0/42: +1 Planck, −1 Haldane. Not shown to pay.
- With 6 runs per target, a difference of 1 run is within noise. Only deep's +3 (competitive inhibition 0 → 3/6) stands out.

## What I would cut to fit deep into the 500-line headline (now 360 + 139 = 499)

deep alone needs ~80 lines after dropping deep2 / factor / pair and compressing. Candidates, from what the data shows. None of them is tested with deep present:
1. **Move the sympy export out of bench_unified** (`sym`, `equation`: 10 lines) to report_v2.py or check_v2.py. It produces the `equation`
   field, not a headline number.
2. **Move the wide / autofe / single / ode suite drivers** (~30 lines) to a suites file next to bench_fast.py. Keep sanity, linreg and classic in the headline.
   Whether these count as "headline" is the owner's call.
3. **Drop `edit` (+ `qedit`, 10 lines)**, possibly `lp0` / `draw0` too (another 8). Edit was accepted in 88 of the 211 runs recovered with deep, but deep's
   labels cover regrow-like changes (contexts around any subtree). This needs an ablation before cutting: classic with deep and without edit.
4. **Fold `wrap` into deep** (9 lines, ~7 saved), keeping only the exp-top flip (2 lines). deep already proposes wrap / unwrap / change of a wrapper on any subtree.
   Same caveat: needs an ablation.
5. The fast path's own extras cost ~10 lines: the pair screen on residuals, the product-growth check, and the warm start. The pair screen matters only at
   p > n with interactions (+3/5 on p500_n50_int); the other two give the odd-term gains. Keep them.

1 + 2 + 3 + 4 ≈ 57 lines (65 with lp0 / draw0). With deep compressed to ~80 lines, that is still ~20 lines over. A further cut would have to come from `block` or the grammar
(level-2 library, ~15 lines). block was accepted in 185 of the 211 recovered runs; I would not cut it without a test.

**Recommendation:** put deep (only) in the headline; leave deep2 / factor in deep_moves.py as optional. Make room with 1 and 2 (no behaviour change).
Then run one classic ablation each for "deep, no edit" and "deep, wrap reduced to the top flip" before cutting 3 / 4.
These conclusions are on fast-path merged with graph-v2 c0bf407. They need a re-check once graph-v2's merge of fast-path on top of e5f0fe6 lands.
