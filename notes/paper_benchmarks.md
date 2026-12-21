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
| TabPFN regression (Hollmann 2025) | OpenML regression tasks (OpenML-CTR23 / AMLB suites) | `www.openml.org` refused (pip `openml` 0.15.2 installs fine, but its API and file hosts are blocked). Needs `www.openml.org` and the file host(s) it redirects to (`api.openml.org`, `data.openml.org`, `openml1.win.tue.nl`) |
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
