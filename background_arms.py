"""The arms beside background_run.py, same seeds and time limit: "hyper" (prior on g alone, 112 sets) and "today" again on 10 sets (does the load of the machine change answers?).   python background_arms.py OPEN OUT k/n"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, glob, pickle, numpy as np, bench_unified as U
SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]; OPEN, OUT = sys.argv[1:3]; k, n = map(int, sys.argv[3].split("/")); Z = {int(q[:-2]): f for f in sorted(glob.glob(OPEN + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}
for arm, P, s in ([("today", {}, s) for s in SEEDS[::11][:10]] + [("hyper", dict(g="hyper"), s) for s in SEEDS])[k::n]:
    if os.path.exists(f"{OUT}/{arm}_{s}.pkl"): continue
    z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; two = bool(y.min() > 0); T = .92 * 120; R = {}
    for noise in ["normal"] + ["lognormal"] * two: q = U.fit1(X, y, noise, budget=(T / 2 if noise == "normal" else T - R["normal"]["secs"]) if two else T, prior=P, seed=0, max_gb=3); R[noise] = dict(logZ=q["logZ"], secs=q["secs"], n=len(q["m"].cache), st=(q["st"].top, q["st"].trees, q["st"].v))
    pickle.dump(R, open(f"{OUT}/{arm}_{s}.tmp", "wb")); os.rename(f"{OUT}/{arm}_{s}.tmp", f"{OUT}/{arm}_{s}.pkl"); print(arm, s, round(sum(q["secs"] for q in R.values())), flush=True)
