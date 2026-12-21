# Structure-mass over-confidence: status (paused, work in progress)

Question: reported top-structure mass 0.98 vs 0.72 recovered on the classic suite (graph-model c14fe4e, `results/unified_classic.jsonl`). No new code committed yet.

## Diagnosis so far (from the existing 240 classic runs; nothing below is tested on graph-v2 yet)
- 25 runs have mass > 0.8 and are not recovered. 12 of them have chains_agree <= 0.67: the chains sit in different modes, yet the
  mass is ~1 because it is renormalised over the visited graphs only (17-113 graphs per run).
- mass x chains_agree repairs the low and middle bins (0.22 -> 0.27 recovered, 0.64 -> 0.68) but not the top bin (0.98 -> 0.77, 35 runs):
  there all chains agree on a wrong graph (Gaussian -> ln(exp(cos x) + c), Coulomb, I.6.2, distance, Hill n=3).
- Hill n=3 (3 runs, mass 0.96-0.99): the refit error is 3e-9, the function is right; the run fails the "no cancelling roots" rule. A criterion / equivalence case, not a wrong posterior.
- The wrong high-mass graphs are approximants with max error 0.5%-9%. Hypothesis, not yet tested: the fixed g = N evidence
  log(1 + N rss / zz) has a floor zz / N, so a misfit below about sd(y) / sqrt(N) (5.8% at N = 300) is under-penalised whatever the noise.
  At 1% noise a 0.5% misfit costs about 1 nat instead of about 33. This is the same defect as in notes/calibration.md.
- graph-v2 (a42779f) still uses g = N in `Model.lev`. Its mass is normalised over every scored structure (`m.cache`, 500-800 per run), not only visited ones.
  Three v2 runs at 1% noise, seed 0: kinetic recovered (mass 0.96), Gaussian recovered (0.99), relativistic not recovered (mass 0.65, visit 0.28, chains agree 0.25). 4-11 s per run.

## Next (in order)
1. `calib_mass.py` (short): graph-v2 on the classic suite (40 targets x 2 noise levels x 3 seeds, normal noise), saving per run: reported mass, visit,
   chains_agree, recovered, lp of the MAP, lp of the hand-written true tree (`m.state(top, [(tree, None)])`, asserted to reproduce the noiseless target).
2. Classify each over-confident failure: truth lp > found lp (search: unvisited competitor) / truth lp < found lp (posterior prefers the approximant) / function right but criterion fails (equivalence).
3. Candidate fixes, each as a reliability diagram before / after on the same runs:
   - Zellner-Siow evidence in place of g = N (set `G.Model.lev` in the driver; 1-D quadrature over g);
   - mass of the top function, merging cache states with identical fitted values;
   - jackknife bound on unvisited mass: Z + (C-1)/C x mass of states reached by one chain only;
   - longer / more chains on the failures only.
4. Minimal plot script (< 30 lines) for figures/calibration.png numbers; line counts in notes (review budget). calibration.py is 380 lines.

## Commands
    git fetch origin graph-v2 && git checkout origin/graph-v2 -- graph_eml.py bench_unified.py && git reset -q graph_eml.py bench_unified.py   # local only, not committed
    python -c "import bench_unified as U, bench_classic as BC; X, y, Xg, fg = BC.data('relativistic m0/sqrt(1-v^2/c^2)', .01, 0); r = U.fit1(X, y, 'normal', seed=0); print(U.key(r['st']), r['mass'], r['visit'], r['chains_agree'], U.check(r, Xg, fg, 1e-6)[0])"
Note: `python calibration.py struct` needs the old files (`git checkout c14fe4e -- graph_eml.py bench_unified.py`); the other subcommands do not depend on them.
