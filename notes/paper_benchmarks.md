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

## Runs (graph-v2 f4cac5a + baselines, `run_paper.py`, 1 thread, 4 cores, results/paper_*.jsonl)
Branch `paper-benchmarks` merged origin/graph-v2 (f4cac5a) and origin/baselines (conflict in bench_autofe.py resolved to graph-v2's copy; not used here). v2 = `bench_unified.fit` with the generating noise (normal), exact criterion of `bench_unified.check` (MAP structure, free constants refit to the noiseless target, tol 1e-6, no cancelling roots); the domain-rule column gave the same count everywhere. Baselines had 1 seed each trait / 3 seeds per Nguyen set; y has 1% noise (sd = 1% rms) for Nguyen and SINDy.
**Criteria differ**: v2 `recovered` is structural (strict). Baselines' `recovered` is numeric only (max |model - truth| < 1% of max |truth| on the noiseless grid; no symbolic check). R2 = test R2 against the noiseless truth on a 1000-point uniform draw inside the training box.

### SuSiE N3finemapping (p = 1001, N = 574, 3 causal SNPs per trait; truth = true_coef support, 0-indexed)
| trait | truth | v2 (secs) | SuSiE L=10 (secs) | spike-and-slab NUTS (secs) |
|---|---|---|---|---|
| 0 | 402, 652, 772 | 385, 652, 776 (61 s): 1 TP, 2 FP | 652, 772 (0.07 s): 2 TP, 0 FP | 652, 776 (56 s): 1 TP, 1 FP |
| 1 | 473, 613, 794 | 794 (60 s): 1 TP, 0 FP | 794 (0.05 s): 1 TP, 0 FP | 613, 794 (53 s): 2 TP, 0 FP |
Exact support recovered: 0/2 for every method. The SNPs are in strong linkage disequilibrium, so neighbours (385 vs 402, 776 vs 772) are near-equivalent; v2's chains agree on the MAP in only 25% of chain-runs, i.e. it is not mixing at p = 1001 in the run length used. The `baselines_fm` SuSiE is the author's simplified version (no prior-variance optimisation / purity filter), not the susieR package.

### Nguyen 1-12 (3 seeds each, 100 points, noise 1%): structural/numeric recoveries and median test R2
| target | v2 | Operon, MDL-selected (default), 30 s | Operon, MSE-selected, 30 s | gplearn, 30 s |
|:---|:---|:---|:---|:---|
| nguyen1 | 0/3, 1.000 | 0/3, 0.993 | 2/3, 1.000 | 1/3, 0.996 |
| nguyen2 | 0/3, 0.999 | 0/3, 0.991 | 3/3, 1.000 | 1/3, 0.984 |
| nguyen3 | 0/3, 0.999 | 0/3, 0.983 | 1/3, 1.000 | 1/3, 0.965 |
| nguyen4 | 0/3, 0.998 | 0/3, 0.997 | 0/3, 1.000 | 0/3, 0.961 |
| nguyen5 | 0/3, 1.000 | 0/3, -0.010 | 0/3, 0.999 | 0/3, 0.594 |
| nguyen6 | 0/3, 1.000 | 0/3, 0.959 | 0/3, 1.000 | 0/3, 0.932 |
| nguyen7 | 0/3, 0.999 | 0/3, 0.999 | 0/3, 0.987 | 0/3, 0.997 |
| nguyen8 | 3/3, 1.000 | 0/3, 0.962 | 0/3, 0.999 | 3/3, 1.000 |
| nguyen9 | 3/3, 1.000 | 0/3, 0.514 | 0/3, 1.000 | 0/3, 0.960 |
| nguyen10 | 0/3, 1.000 | 0/3, 0.877 | 1/3, 1.000 | 1/3, 0.986 |
| nguyen11 | 3/3, 1.000 | 0/3, 0.541 | 0/3, 0.999 | 0/3, 0.559 |
| nguyen12 | 0/3, 0.999 | 0/3, 0.878 | 0/3, 1.000 | 0/3, 0.888 |
| total | 9/36, median R2 0.9997, 4.6 s | 0/36, 0.960, 30 s | 7/36, 0.9997, 30 s | 7/36, 0.961, 30 s |
Notes. (1) v2 reaches R2 ~ 1 everywhere but recovers the structure only on nguyen8, 9, 11: on the polynomials 1-4 it prefers a cheaper non-polynomial fit (e.g. nguyen1 -> `exp(x) + sin(x) + x`, R2 1.000, 3 roots), which the strict criterion counts as a failure. (2) Operon's default model selection (minimum description length) returns a near-constant model on several sets (nguyen5 R2 -0.01); the MSE-selected variant is reported separately and is the fair accuracy comparison. The `baselines_fm.m_operon` setting (500k evaluations, a few s) gave the same MDL-selected 0/36. Operon symbols: add sub mul div exp log sqrt square sin cos; gplearn: add sub mul div sin cos log sqrt. Results files: paper_nguyen_{v2,operon,operon30,operon30mse,gplearn}.jsonl.

### SINDy right-hand sides (1000 training points of the trajectory, 1% noise on dx/dt, test on 2000 other points, tol 1e-6), v2 only
| system | components | v2 recovered | test R2 | secs/run |
|---|---|---|---|---|
| lorenz | 3 | 3/3 | 1.000 | 13-22 |
| lotka_volterra | 2 | 2/2 | 1.000 | 13-22 |
| roessler | 3 | 3/3 | 1.000 | 13-23 |
| michaelis_menten | 1 | 1/1 (500 train / 500 test points: the trajectory has only 1000) | 1.000 | 4 |

SINDy note: all 9 right-hand-side components recovered exactly (structure + constants within the Laplace intervals). Noise-free derivatives are the SINDy setting; with 1% noise v2 still finds the true form because these sets are polynomial / rational, the Michaelis-Menten form `-0.6 + 0.18/(x + 0.3)` is the same function as -0.6 x/(0.3 + x). No baseline was run on SINDy sets (not requested). Files: paper_sindy.jsonl.
