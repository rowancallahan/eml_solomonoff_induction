# Benchmarks from the baselines' own papers (collected, no method run on them)

Loader: `data_papers.py` (`python data_papers.py fetch | manifest | check`; `load(name) -> (X, y, truth_or_None, meta)`).
Manifest: `data/papers/manifest.json` (sha256 per downloaded file, URL per file, sha256 of X,y bytes for generated sets; numpy 2.5.3).
`check` re-hashes every file and loads all 155 datasets. SRBench raw files (488 MB) are gitignored: `fetch` re-downloads, manifest verifies.
Allowed hosts used: raw.githubusercontent.com, media.githubusercontent.com, PyPI. Everything else listed under "Not obtained".

| Method / paper | Dataset (loader name) | Source | Size (n x p) | Truth eq. | How obtained |
|---|---|---|---|---|---|
| SRBench (La Cava 2021): ground-truth | 119 Feynman (`feynman_*`) | PMLB, `media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/<name>/<name>.tsv.gz` | 100000 x 1-9 | yes (metadata.yaml) | name list reused from origin/srbench `data/srbench_names.txt` (copied; drop the copy once srbench merges); same URLs as its `fetch` |
| SRBench: ground-truth | 14 Strogatz (`strogatz_*`) | PMLB, same host | 400 x 2 | yes (metadata.yaml) | idem |
| Sparse regression (lasso / stability selection / hdi) | riboflavin (`riboflavin`) | `raw.githubusercontent.com/cran/hdi/master/data/riboflavin.RData` (CRAN mirror) | 71 x 4088 | no | R data -> `rdata` pip package; y = log production rate |
| SuSiE (Wang 2020 JRSSB) | N3finemapping (`susie_trait0`, `susie_trait1`) | `raw.githubusercontent.com/stephenslab/susieR/master/data/N3finemapping.RData` | 574 x 1001 | yes (`true_coef`, 3 causal SNPs per trait for trait 0: 402, 652, 772) | real genotypes + simulated phenotypes, the package's own simulation design; 2 traits |
| Classic sparse | diabetes (`diabetes`) | scikit-learn repo `datasets/data/diabetes_data_raw.csv.gz` + `diabetes_target.csv.gz` | 442 x 10 | no | raw unscaled columns |
| Classic sparse | prostate (`prostate`) | `cran/lasso2/master/data/Prostate.rda` (Stamey 1989, same 97 x 8 as ESL) | 97 x 8 | no | `rdata` |
| Operon (Burlacu 2020), SRBench-synth | Nguyen 1-12 (`nguyen1`..`nguyen12`) | formulas and ranges of Uy et al. 2011 | 100 x 1-2 (seed 0, noise-free) | yes | generated; n=100 and uniform sampling are OUR choice (Uy: 20 pts) |
| PySR (Cranmer 2023) | README toy (`pysr_toy`) | PySR README: 2.5382 cos(x3) + x0^2 - 0.5, X ~ N(0,1) | 100 x 5 | yes | generated (seed 0) |
| SINDy (Brunton 2016) | `lorenz`, `lotka_volterra`, `roessler` | standard parameters (10, 28, 8/3; 1, .5, .25, 1; .2, .2, 5.7) | 2000-10000 x 2-3, y = exact dx/dt (n x d) | yes (list of d strings) | generated with scipy `solve_ivp`, dt = .01; initial states and T are OUR choice |
| SINDy-PI (Kaheman 2020) | `michaelis_menten` | dx/dt = -0.6 x/(0.3 + x) | 1000 x 1 | yes | generated; the paper's parameters were not verified (paper host blocked), ours |

## Not obtained (exact hosts needed, or no accessible source)
| Method / paper | Wanted | Blocker |
|---|---|---|
| Bayesian Machine Scientist (Guimera 2020) | its real datasets / synthetic tests (GitHub rguimera/machine-scientist) | `github.com` 403; `raw.githubusercontent.com/rguimera/machine-scientist/{master,main,HEAD}/README.md` all 404 (repo path wrong or not exposed); paper hosts `www.science.org`, `pmc.ncbi.nlm.nih.gov`, `europepmc.org` blocked, so the dataset list is unverified. Needs `github.com` (clone) or the correct raw path |
| TabPFN regression (Hollmann 2025) | OpenML regression tasks (OpenML-CTR23 / AMLB suites) | (now fetched, see "Real datasets" below; was: `www.openml.org` refused (pip `openml` 0.15.2 installs fine, but its API and file hosts are blocked). Needs `www.openml.org` and the file host(s) it redirects to (`api.openml.org`, `data.openml.org`, `openml1.win.tue.nl`) |
| SISSO (Ouyang 2018) | materials data (82 octet binaries, NOMAD) | repo example paths unknown (`api.github.com` 403, guessed `examples/*/train.dat` 404); Ghiringhelli 2015 data lives on `nomad-lab.eu` / `analytics-toolkit.nomad-coe.eu` (not tried). Needs `github.com` or exact raw paths |
| autofeat (Horn 2019) | its regression datasets (UCI / OpenML: diabetes, concrete, forest fires, ...) | list unverified (`arxiv.org` blocked); UCI `archive.ics.uci.edu` blocked; diabetes collected above |
| Operon / Vladislavleva real sets | Chemical-I, Friedman-II, Poly-10, Tower, Wine | HeuristicLab / `bitbucket.org` hosts not allowed; not in PMLB. Keijzer / Vladislavleva / Pagie / Korns formulas not generated yet (formulas from memory, to be checked) |
| ESL / Hastie | original prostate.data | `web.stanford.edu` blocked (lasso2 copy used instead) |
| other blocked hosts met | | `zenodo.org`, `huggingface.co` (401) / `hf.co`, `cs.cmu.edu`, `www4.stat.ncsu.edu`, `cran.r-project.org` |

## Runs (v2 = origin/graph-v2 fbadc8b merged; reference baselines; `run_paper.py`, 1 thread/process, results/paper_*.jsonl)
The first round (f4cac5a, ports of SuSiE / spike-and-slab) is superseded and removed from the results (see git history). Reference packages: susieR 0.14.2 and BoomSpikeSlab 1.2.7 (conda-forge env `ref`, `bl_ref.py` settings: susie L=10, PIP > .5; lm.spike 3000 iterations, expected model size 5, inclusion > .5), PySR 2.7.3 (pip, Julia from julialang-s3; `pkg.julialang.org` was refused and the run worked anyway), pyoperon, gplearn. Operon / gplearn rows are unchanged from round 1 (same code, same data).
v2 = `bench_unified.fit` (G.fast) with the generating noise (normal); `v2 strict` = bench_unified.check (MAP structure, constants refit to the noiseless target, tol 1e-6, no cancelling roots). `v2 numeric` / baselines = max |model - truth| < 1% of max |truth| on a 1000-point noiseless grid inside the training box (same check for every method, no symbolic check). R2 = test R2 vs the noiseless truth. Nguyen: 100 points, 1% noise (sd = 1% rms), 3 seeds; baselines 30 s wall, 1 thread.

### Nguyen 1-12: recoveries per 3 seeds, median test R2
| target | v2 strict | v2 numeric | PySR | Operon MSE-sel. | Operon MDL (default) | gplearn |
|:---|:---|:---|:---|:---|:---|:---|
| nguyen1 | 0/3, 1.000 | 3/3, 1.000 | 3/3, 1.000 | 2/3, 1.000 | 0/3, 0.993 | 1/3, 0.996 |
| nguyen2 | 0/3, 0.999 | 0/3, 0.999 | 3/3, 1.000 | 3/3, 1.000 | 0/3, 0.991 | 1/3, 0.984 |
| nguyen3 | 0/3, 0.999 | 0/3, 0.999 | 3/3, 1.000 | 1/3, 1.000 | 0/3, 0.983 | 1/3, 0.965 |
| nguyen4 | 0/3, 0.998 | 0/3, 0.998 | 3/3, 1.000 | 0/3, 1.000 | 0/3, 0.997 | 0/3, 0.961 |
| nguyen5 | 0/3, 1.000 | 3/3, 1.000 | 3/3, 1.000 | 0/3, 0.999 | 0/3, -0.010 | 0/3, 0.594 |
| nguyen6 | 0/3, 1.000 | 0/3, 1.000 | 3/3, 1.000 | 0/3, 1.000 | 0/3, 0.959 | 0/3, 0.932 |
| nguyen7 | 0/3, 0.999 | 0/3, 0.999 | 3/3, 1.000 | 0/3, 0.987 | 0/3, 0.999 | 0/3, 0.997 |
| nguyen8 | 3/3, 1.000 | 3/3, 1.000 | 3/3, 1.000 | 0/3, 0.999 | 0/3, 0.962 | 3/3, 1.000 |
| nguyen9 | 3/3, 1.000 | 3/3, 1.000 | 3/3, 1.000 | 0/3, 1.000 | 0/3, 0.514 | 0/3, 0.960 |
| nguyen10 | 1/3, 1.000 | 1/3, 1.000 | 3/3, 1.000 | 1/3, 1.000 | 0/3, 0.877 | 1/3, 0.986 |
| nguyen11 | 3/3, 1.000 | 3/3, 1.000 | 1/3, 0.998 | 0/3, 0.999 | 0/3, 0.541 | 0/3, 0.559 |
| nguyen12 | 0/3, 1.000 | 3/3, 1.000 | 0/3, 1.000 | 0/3, 1.000 | 0/3, 0.878 | 0/3, 0.888 |
| total | 10/36 (median R2 0.9998, 9.1 s) | 19/36 | 31/36 (1.000, 30 s) | 7/36 (0.9997, 30 s) | 0/36 (0.960) | 7/36 (0.961) |
PySR is clearly the strongest on this suite (31/36 numeric). v2 numeric 19/36: on nguyen2, 3, 4, 6, 7 it reaches R2 ~ 0.999-1.000 but its max error on the grid exceeds 1% (cheaper exp / sin / log approximations of the polynomials and of sin(x) + sin(x + x^2)); nguyen12 is numeric-only (strict structure fails). The strict-to-numeric gap (10 -> 19) shows that about half of v2's strict failures are near-equivalent functions that the 2^-bits prior prefers. Operon's default MDL selection returns near-constant models (nguyen5 R2 -0.01); the MSE-selected variant is the fair accuracy comparison. PySR operators: + - * / exp log sqrt square sin cos, maxsize 30; the first PySR call also installed Julia (its `secs` is not a run time; the nguyen1 seed 0 row is wrong by ~270 s, the reported median is unaffected).

### SINDy right-hand sides (v2 only; 1000 training points, 1% noise on dx/dt, test on other trajectory points)
Lorenz 3/3, Lotka-Volterra 2/2, Roessler 3/3, Michaelis-Menten 1/1 (500 train / 500 test points), strict and numeric, test R2 >= 0.99999, 6-36 s per component at fbadc8b. Michaelis-Menten parameters (0.6, 0.3) are ours, not verified against the SINDy-PI paper.

### SuSiE N3finemapping (p = 1001, N = 574, 3 causal SNPs per trait; 0-indexed truth)
| trait | truth | v2 fbadc8b (secs) | v2, 4 chains, 3x sweeps, no early stop (secs) | susieR L=10 (secs) | BoomSpikeSlab (secs) |
|---|---|---|---|---|---|
| 0 | 402, 652, 772 | 385, 652, 776: 1 TP, 2 FP (6 s) | same MAP (440 s) | 652, 772: 2 TP, 0 FP (2 s) | 652, 772: 2 TP, 0 FP (14 s) |
| 1 | 473, 613, 794 | 794: 1 TP, 0 FP (10 s) | same MAP (478 s) | 794: 1 TP, 0 FP (2 s) | 794: 1 TP, 0 FP (13 s) |
No method recovers the exact support on either trait (the SNPs are in strong linkage disequilibrium with neighbours). The two R packages agree with each other and find more on trait 0 (2/3, no FP) than v2. Is the 25% chain agreement a mixing problem? v2's default run (4 chains, fast driver): all four chains reach the same best state (log posterior -1386.5 trait 0, -1001.04 trait 1; modal-state agreement 0.25 and 1.00). The long run (3x sweeps, no early stop) finds the same MAP, but only the two chains that start at the screen's best state stay there; the two chains started from the empty state remain at -1931.9 / -1953.8 (trait 0) and -1568.7 / -1599.9 (trait 1) after 120 sweeps, 550-950 nats worse, i.e. they have not mixed at all, so tripling the sweeps does not fix it. I did not score the true support under the v2 posterior, so it is not checked whether the truth outscores the found MAP. Time: v2 (6-10 s) is 3-5x slower than susieR (2 s) and about 1.5-2x faster than BoomSpikeSlab (13-14 s); v2 is less accurate than both on trait 0.

## Score-gap diagnosis (diagnose.py, diagnose_chains.py; results/diag_*.jsonl; code fbadc8b, no new methods)
**Correction to the previous section.** I wrote that the long N3finemapping run's odd chains "started from the empty state". They did not. With `stop=None` (my long run) `G.run` starts the odd chains at the END of the greedy path (80 overfitted roots, lp -1943 / -1592); only with `stop` set (the default `fast` driver) do they start empty. So the 550-950 nat stall is a stall of the overfitted start, not of the empty one (below).

### 1. Truth vs MAP under v2's posterior
`truth_lp` = `Model.state(top, true trees)` (constants Laplace-marginalised, then `polish`), same target and same data as the MAP's lp (the MAP is the polished `fit` result, fbadc8b, seed = run seed). For polynomials the cheapest of the encodings tried is used (x^4 = sq(sq x); x^5 = x * x^4 or x^2 * x^3; x^6 = cube(sq x) or sq(cube x)). Class: search miss (truth lp > MAP lp); prior miss (truth lp < MAP lp, truth log-evidence `lev` > MAP's); likelihood miss (both lower; `lev` includes the g-prior / Laplace Occam charge per coefficient). d = truth - MAP, in nats; bits = description length of the roots (`G.bits`).

| target | numeric ok | class (3 seeds) | d lp | d lev | d prior | MAP form (bits) | true form (bits) |
|---|---|---|---|---|---|---|---|
| nguyen1 | 3/3 | prior | -0.5 | +0.2 | -0.7 | exp(x) + sin(x) + x (19.1) | cube + sq + x (20.1) |
| nguyen2 | 0/3 | prior | -8.4 | +0.5 | -8.9 | sq(exp x) + x (15.0) | cube + sq(sq) + sq + x (29.4) |
| nguyen3 | 0/3 | likelihood | -19.1 | -3.0 | -16.1 | sin(exp x) + x (16.0) | x, x^2, x^3, x^4, x^5 (42.2) |
| nguyen4 | 0/3 | likelihood | -28.6 | -3.0 | -25.8 | exp(exp x) + x (11.8) | x ... x^6 (53.5) |
| nguyen5 | 3/3 | prior | -5.1 | +3.9 | -9.0 | cos(c x) (13.3) | cos x * sin(x^2) (26.2) |
| nguyen6 | 0/3 | prior | -4.9 | +2.5 | -7.5 | exp(cos(exp x)) + x (19.1) | sin(x + x^2) + sin x (29.3) |
| nguyen7 | 0/3 | prior | -21.2 | +2.6 | -23.8 | x (3.1) | ln(1 + x^2) + ln(1 + x) (37.5) |
| nguyen8, 9, 11 | 3/3 | tie (truth = MAP) | 0 | 0 | 0 | same | same |
| nguyen10 | 1/3 | search (seeds 0, 1), tie (seed 2) | +4.5 / +4.8 / 0 | +3.8 / +4.1 / 0 | +0.7 | exp: ln(sin x) + x2^2 (22.6) | sin x * cos y (23.6) |
| nguyen12 | 3/3 | prior | -3.4 | +0.5 | -3.9 | cos(exp x) + exp x + sq y + y (30.8) | x^4 - x^3 + ... (36.4) |
Numeric failures (17 runs): 9 prior misses, 6 likelihood misses, 2 search misses (nguyen10 seeds 0, 1). Over all 36 runs: 18 prior, 16 likelihood (10 of them exact ties: truth = MAP), 2 search.
- **The suspicion is right: polynomials are expensive.** The true polynomial costs 20.1 / 29.4 / 42.2 / 53.5 bits for degree 3 / 4 / 5 / 6 (about +12 bits per extra power, since each power is another root with its own (K+1) and pointer charges), while v2's exp / sin form costs 11-19 bits. A power x^k that is not a root of a cheaper tree must be built from sq / cube / mul, and every root also pays the K! ordering term. The prior alone accounts for -8.9 (nguyen2), -16.1 (nguyen3), -25.8 (nguyen4) nats against the truth; in nguyen2 the truth even fits better (+0.5). With 100 points and 1% noise the data cannot pay that. Nguyen 3 and 4 are "likelihood" because the cheaper wrong form also has a smaller Occam charge (2 fewer coefficients), which dominates its slightly worse residual.
- Nguyen7 is the extreme case: the MAP is plain `x` (3.1 bits), 23.8 nats of prior cheaper than the truth, which fits only 2.6 nats better on [0, 2] with 1% noise.
- Only nguyen10 is a search miss: truth `sin(x) * cos(y)` scores 4.5-4.8 nats above the MAP `exp: ln(sin x) + y^2` (the sampler found a wrong exp-top state). That is a real sampler gap, in 2 of 3 seeds.
- So the failures are mainly the prior (and, for nguyen3 and 4, the evidence Occam charge), not search.

### N3finemapping, truth vs MAP
| trait | MAP lp | truth {402, 652, 772} / {473, 613, 794} lp | d lp | d lev | d prior | class |
|---|---|---|---|---|---|---|
| 0 | -1386.5 ({385, 652, 776}) | -1387.7 | -1.2 | -1.2 | 0.0 | likelihood: a tie (1.2 nats; LD neighbours fit equally well) |
| 1 | -1001.04 ({794}) | -1012.9 | -11.9 | +5.8 | -17.7 | prior: the 3-SNP truth fits 5.8 nats better, but two extra roots cost 17.7 nats (~8.9 nats = 12.8 bits each) |
For trait 0, the susieR support {652, 772} scores -1388.8 (lev -1369.0, prior -19.8): also within 2.3 nats of the MAP. v2's MAP choice is posterior-consistent in both traits: the truth is not out-scored by search failure, it is not better supported (trait 0: tied under LD; trait 1: weak effects, the third root and the tiny coefficient of SNP 473, 0.037, are not worth 8.9 nats each).

### 2. N3finemapping chains (stage 0: `informed` moves only; 20 sweeps x 10 steps, beta = 1, first 20 sweeps)
- **Coverage.** The stage-0 pool is complete: `m.pt` has 1001 trees = 1001 leaves for p = 1001 (the `keep = 900` screen keeps every shallow entry, i.e. every leaf). `informed` scores all 1001 adds, every delete and all roots x 1001 swaps with the rank-1 table, so nothing is capped. The only cap is `T = 600` best trees for the pair / block tables, and those moves are not used in stage 0 (they appear in stage 2, over the chains' variables only).
- **Moves accepted in 20 sweeps (200 steps; add / delete / swap / rejected):**

| trait | start | add | delete | swap | rejected | K and lp after 20 sweeps |
|---|---|---|---|---|---|---|
| 0 | empty (K=0, lp -1409) | 7 | 4 | 136 | 53 | K=3, -1390.6 (K=3, -1387 already after 4 sweeps) |
| 0 | greedy best (K=3) | 4 | 4 | 139 | 53 | K=3, -1390.6 (same trajectory) |
| 0 | greedy end (K=80, lp -1943) | 0 | 2 | 197 | 1 | K=78, -1990 (worse, still falling) |
| 1 | empty | 18 | 16 | 84 | 82 | K=2, -1003.3 (-1014 after 4 sweeps) |
| 1 | greedy best (K=1) | 25 | 24 | 79 | 72 | K=2, -1003.3 |
| 1 | greedy end (K=80, lp -1592) | 0 | 2 | 196 | 2 | K=78, -1619.5 |
The chain from the empty state is fine: it adds three SNPs in the first sweeps and then mostly swaps SNPs (LD neighbours), i.e. it mixes among near-equivalent supports. The stalled chains are the ones started at the overfitted end of the greedy path: 197 of 200 accepted moves are swaps among 80 roots (80 x 1001 swap neighbours against 80 deletes), only 2 deletes in 20 sweeps, and the swaps keep lowering lp (-1943 -> -1990). Local informed moves cannot leave that region at this beta in a feasible run length, and the fast driver never uses that start (it starts odd chains empty). So: the "25% chain agreement" is not failed search; it is chains swapping among LD-equivalent supports (modal-state agreement is low where several supports tie within ~2 nats), while all chains reach the same best lp (-1386.5, -1001.04).

## Real datasets (OpenML / UCI / PMLB black-box) and v2 vs baselines
**Added to `data_papers.py`** (now 330 datasets; hosts `www.openml.org` incl. its s3 redirect, `archive.ics.uci.edu`, PMLB via `media.githubusercontent.com`; `api.openml.org` redirects and `data.openml.org` is 403 but not needed): `ctr23_*` = the 35 sets of OpenML-CTR23 (study 353, the curated regression suite used for TabPFN-style benchmarks; list in `data/papers/openml_ctr23.tsv`, raw ARFF in `data/papers/openml/`, gitignored), `pmlb_*` = the 138 PMLB regression sets that are not Feynman/Strogatz (the SRBench black-box pool; names in `data/papers/pmlb_bb.txt`; gitignored), `uci_yacht`, `uci_auto_mpg` (UCI zips, committed). Whether these are exactly the sets in the TabPFN and AutoFeat papers is not verified (both papers unreachable): CTR23 contains concrete, airfoil, energy efficiency, forest fires, wine, abalone; UCI combined-cycle power plant was skipped (xlsx/ods only). The pip `openml` package does not build here (liac-arff), so the loader parses ARFF itself; nominal columns become category codes, missing values 0. Two PMLB files (`auto_insurance_losses`, `auto_insurance_price`) contain NaN features as published. Manifest: sha256 of 446 files. **No overlap with the frozen holdout** (`python data_papers.py holdout`: asserts the holdout manifest hash starts f88a9b1d, none of the 62 holdout dataset names is a name here, and none of the 446 file hashes equals a holdout file hash).

**Protocol** (`run_real.py`, results/real_paper.jsonl): 28 datasets (16 CTR23 numeric sets with p <= 32, yacht, auto-mpg, 10 seeded-random PMLB sets with 300 <= n and p <= 20), at most 1500 rows (seed 0). Main input = the feature with the largest |correlation| with y; the lower ~70% of its range is the training pool (80/20 random split into train and in-range test), the rest is the extrapolation test (ties: the cut is a data value). R2 on the real (noisy) target. v2 = fbadc8b `bench_unified.fit` with the domain rule (Normal vs LogNormal when y > 0), wall limit 900 s per fit; PySR and Operon (MSE-selected, 30 s, 1 thread, as in the Nguyen runs); LassoCV (5-fold, standardised); sklearn HistGradientBoosting (defaults). **TabPFN not run**: not installed (needs torch and weights from huggingface, which is blocked here). Size = v2 nodes + roots, PySR complexity, Operon length, lasso non-zeros + 1, GBM total leaves.

| dataset                             | n_tr/ex   | v2 in   |   pysr in |   operon in |   lasso in |   gbm in | v2 ex   |   pysr ex |      operon ex |   lasso ex |   gbm ex |   v2 size |   pysr size |
|:------------------------------------|:----------|:--------|----------:|------------:|-----------:|---------:|:--------|----------:|---------------:|-----------:|---------:|----------:|------------:|
| ctr23_QSAR_fish_toxicity            | 508/272   | 0.49    |      0.16 |   -44748.1  |       0.51 |     0.52 | 0.03    |     -0.76 |    0.02        |       0.15 |     0.17 |        12 |           6 |
| ctr23_abalone                       | 843/446   | 0.42    |      0.49 |      -10.8  |       0.22 |     0.38 | 0.01    |      0.19 |    0.3         |       0.24 |    -0.23 |        11 |           8 |
| ctr23_airfoil_self_noise            | 862/422   | TO      |      0.26 |        0.6  |       0.3  |     0.89 | TO      |      0.4  |   -1.08465e+06 |       0.28 |     0.27 |           |           7 |
| ctr23_california_housing            | 840/450   | 0.58    |      0.25 |        0.58 |       0.51 |     0.56 | -7.47   |      0.34 |  -17.73        |       0.55 |    -0.32 |        22 |           7 |
| ctr23_concrete_compressive_strength | 575/311   | TO      |      0.61 |        0.85 |       0.62 |     0.93 | TO      |      0.48 |    0.31        |       0.28 |     0.57 |           |          10 |
| ctr23_cpu_activity                  | 840/450   | 0.99    |      0.97 |        0.99 |       0.77 |     0.98 | 0.57    |     -0.13 |    0.49        |      -5.16 |     0.65 |        27 |          11 |
| ctr23_energy_efficiency             | 430/230   | 1.00    |      0.96 |        0.99 |       0.96 |     0.98 | 0.75    |      0.39 |    0.87        |       0.48 |    -2.19 |        48 |          12 |
| ctr23_forest_fires                  | 290/154   | -0.00   |     -0.16 |        0.19 |      -0    |     0.15 | -0.02   |     -0.03 |   -0.02        |      -0.02 |    -0.03 |         0 |          14 |
| ctr23_grid_stability                | 740/575   | 0.79    |      0.5  |        0.67 |       0.44 |     0.76 | -2.13   |     -8.11 |   -5.54        |      -6.53 |    -5.32 |        56 |          28 |
| ctr23_kin8nm                        | 840/450   | 0.50    |      0.09 |        0.58 |       0.24 |     0.59 | -2.16   |     -1.88 |   -0.15        |      -0.02 |     0.12 |        31 |           5 |
| ctr23_naval_propulsion_plant        | 840/450   | 1.00    |      0.01 |        1    |       0.83 |     0.97 | -297.69 |     -0.77 |  -90.22        |     -15.07 |    -0.41 |        45 |           4 |
| ctr23_physiochemical_protein        | 840/450   | 0.17    |      0.08 |        0.15 |       0.19 |     0.25 | 0.06    |     -0.41 |   -0.01        |      -0.06 |     0.04 |        12 |           5 |
| ctr23_pumadyn32nh                   | 840/450   | 0.13    |      0.57 |        0.53 |       0.12 |     0.48 | 0.03    |      0.73 |    0.58        |       0.01 |     0.14 |         2 |           6 |
| ctr23_red_wine                      | 849/438   | 0.19    |      0.16 |        0.22 |       0.2  |     0.3  | 0.25    |      0.18 |   -2.15        |       0.23 |    -0.16 |         7 |           6 |
| ctr23_space_ga                      | 840/450   | 0.50    |      0.36 |        0.41 |       0.36 |     0.51 | 0.06    |     -0.97 |   -0.12        |       0.13 |    -0.25 |        23 |          12 |
| ctr23_white_wine                    | 839/451   | 0.10    |      0.04 |        0.12 |       0.11 |     0.27 | -0.23   |     -1.03 |    0.11        |      -0.34 |    -0.09 |        10 |           4 |
| pmlb_1027_ESL                       | 337/66    | 0.85    |      0.79 |        0.84 |       0.85 |     0.82 | 0.53    |      0.45 |    0.54        |       0.56 |     0.25 |         8 |           8 |
| pmlb_1028_SWD                       | 489/388   | 0.34    |      0.21 |        0.38 |       0.41 |     0.37 | -0.33   |     -0.03 |   -0.28        |      -0.23 |    -0.02 |         8 |           4 |
| pmlb_1030_ERA                       | 592/259   | 0.24    |      0.2  |        0.27 |       0.28 |     0.28 | 0.32    |     -0.1  | -119.87        |       0.28 |     0.11 |         7 |           4 |
| pmlb_1201_BNG_breastTumor           | 909/363   | 0.07    |      0.07 |        0.1  |       0.03 |     0.04 | -0.03   |     -0.03 |   -0.04        |      -0.07 |    -0.17 |         4 |           7 |
| pmlb_215_2dplanes                   | 592/760   | 0.91    |      0.87 |        0.9  |       0.9  |     0.89 | -4.17   |     -4.19 |   -4.19        |      -4.15 |    -4.2  |         6 |           9 |
| pmlb_225_puma8NH                    | 840/450   | 0.76    |      0.62 |        0.77 |       0.52 |     0.72 | -0.10   |      0.43 |    0.17        |      -0.69 |    -0.22 |        14 |           6 |
| pmlb_547_no2                        | 280/150   | 0.54    |      0.32 |        0.49 |       0.55 |     0.57 | -1.22   |      0.04 |   -0.91        |       0.16 |     0.22 |        10 |           6 |
| pmlb_574_house_16H                  | 840/450   | 0.27    |      0.28 |        0.27 |       0.25 |     0.51 | -0.03   |     -0.43 |    0.22        |      -0.79 |     0.17 |        21 |           9 |
| pmlb_609_fri_c0_1000_5              | 560/300   | 0.96    |      0.87 |        0.95 |       0.71 |     0.89 | 0.94    |      0.86 |    0.95        |       0.6  |     0.61 |        27 |          21 |
| pmlb_631_fri_c1_500_5               | 280/150   | 0.96    |      0.89 |        0.96 |       0.12 |     0.86 | 0.96    |      0.84 |    0.97        |       0.2  |     0.71 |        32 |          24 |
| uci_auto_mpg                        | 219/118   | 0.74    |      0.66 |        0.73 |       0.7  |     0.76 | -0.00   |     -3.32 |   -5.03        |      -5.12 |     0.05 |         7 |           4 |
| uci_yacht                           | 176/88    | 0.95    |      0.99 |        0.99 |       0.82 |     0.98 | -30.52  |      0.87 |  nan           |      -2.14 |    -2.27 |        18 |          25 |

v2 timed out (900 s) on `airfoil_self_noise` and `concrete_compressive_strength`; the 26 other datasets have all five methods. Medians over those 26 (in-range R2 / extrapolation R2 / size): v2 0.518 / -0.013 / 12; PySR 0.338 / -0.028 / 7; Operon 0.552 / -0.034 / 34; lasso 0.425 / -0.020 / 7.5; GBM 0.564 / -0.023 / 2988 leaves. v2's median fit time is 46 s (PySR and Operon 30 s by budget, lasso < 0.1 s, GBM 0.1 s). Head to head on the 26: in-range v2 beats PySR 22/26, lasso 18/26, Operon 13/26, GBM 12/26; extrapolation v2 beats PySR 17/26, lasso 14/26, Operon 13/26, GBM 14/26. Mean rank (1 = best, 5 methods): in-range GBM 2.35, Operon 2.42, v2 2.50, lasso 3.62, PySR 4.12; extrapolation v2 2.77, Operon 2.92, GBM 2.92, lasso 3.04, PySR 3.35.
Reading: on real tabular data v2 is competitive in-range (third by mean rank, ahead of lasso and PySR, below GBM / Operon by a small margin) with an equation of median size 12; extrapolation R2 is near zero for every method (median about -0.02), so no method extrapolates these real sets, and v2's blow-ups are among the largest (naval_propulsion_plant -298, yacht -31, california_housing -7.5; Operon's are also large: airfoil -1e6, naval -90, ERA -120, california -18). v2 returns the empty model on forest_fires (size 0, R2 0) and the PySR/Operon default models are unstable on some sets (Operon in-range R2 of -44748 on QSAR_fish_toxicity). One seed, one split per dataset, 30 s baselines: differences of a few hundredths of R2 are not significant.
