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
