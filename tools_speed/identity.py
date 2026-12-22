"""Identity check for speed changes: the same equation and the same score at the same amount of search, on the 45 fixed sets (identity_sets.tsv) and the 20 frozen draws (check_merge20.py).
The clock of the search is replaced by a count of exact fits (calls of model.Model.fit), so a deadline is a number of steps and does not depend on speed; wall time is measured from outside.
usage (cwd = grid-mae checkout, for the loaders): python identity.py CODE_DIR SPEC STEPS -> one JSON row per noise model.  SPEC: SUITE<TAB>CASE<TAB>SEED as in identity_sets.tsv | frozen<TAB>-<TAB>SEED | n10k<TAB>A or B<TAB>0
STEPS: a number of fits per noise model | "pilot:SECONDS" = the real clock with that budget per noise model, to choose STEPS (reports fits and whether the clock stopped the search)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [sys.argv[1], here, os.getcwd()]
import json, time, resource, numpy as np, bench_unified as U, infer, model
s, c, k = sys.argv[2].split("\t"); k = int(k); assert k < 900_000; kw = dict(seed=k, max_gb=3)
if s == "frozen": import bench_synth as BS; D = BS.data(k); X, y, noise = D["X"], D["y"], D["noise"]
elif s == "n10k":  # N = 10,000 (timing group): A = a ratio and a product on 5 inputs, B = additive with an exp and a product on 8; seeds 770,000 / 770,001 as in profile_run.py
    rng = np.random.default_rng(770_000 + (c == "B")); X = rng.uniform(.5, 3, (10_000, 5 if c == "A" else 8)); noise = "normal"; kw["seed"] = 0
    f = X[:, 0] * X[:, 1] / (1 + X[:, 2]) + X[:, 3] if c == "A" else 1 + X[:, 0] - X[:, 4] + 2 * np.exp(-.7 * X[:, 2]) + X[:, 5] * X[:, 6]; y = f + f.std() / np.sqrt(20) * rng.standard_normal(10_000)
elif s == "p1000": import p1000 as P; X, y = P.data(int(c), k)[:2]; noise = "normal"; kw["seed"] = 0
elif s in ("fair_term", "new_forms", "random"): import grid_mae as GM, rand_like as L; X, y, _ = GM.data(s, c, k); noise = L.cell(s, GM.CELL[s].index((c, k)))[4] if s != "random" else "normal"
else: import grid_v2 as GV; X, y, noise = GV.data(s, c, k)[:3]
n = [0]; fit0 = model.Model.fit
def fit(*a, **b): n[0] += 1; return fit0(*a, **b)
model.Model.fit = fit; pilot = sys.argv[3].startswith("pilot:"); B = float(sys.argv[3].split(":")[-1])
class Steps: time = staticmethod(lambda: n[0])
if not pilot: infer.time = Steps
for nz in [noise] + (["lognormal" if noise == "normal" else "normal"] if y.min() > 0 and noise != "poisson" else []):
    n[0] = 0; t = time.time(); r = U.fit1(X, y, nz, budget=B, **kw); st, m = r["st"], r["m"]; secs = time.time() - t
    print(json.dumps(dict(suite=s, case=c, seed=k, noise=nz, N=len(y), p=X.shape[1], steps=sys.argv[3], fits=n[0], clock_stopped=bool(pilot and secs > .97 * B), secs=round(secs, 2), key=U.key(st), lp=float(st.lp), logZ=float(r["logZ"]),
                          n_scored=len(m.cache), expanded=bool(m.expanded), sweeps=[m.sweeps_shallow, m.sweeps], rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)), flush=True)
