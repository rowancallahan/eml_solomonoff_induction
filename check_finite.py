"""(1) model.box is sound: a tree it accepts is finite and inside the interval at 2000 random points of the box (random grammar trees, constants from their grid, boxes with and without 0).
(2) which stored answers of the 120 s grid (results/grid_combined_*.jsonl, d0c08b9) does the condition reject: only those reported equations must change.  usage: python check_finite.py"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, glob, sys, numpy as np
import model as M, infer as I, rand_diag as RD
rng = np.random.default_rng(0); T = I.grammar([0, 1], 2); ok = n = 0
for lo in (-2., 0., .5):
    X = rng.uniform(lo, 3, (2000, 2)); X[:4] = [[lo, lo], [lo, 3], [3, lo], [3, 3]]
    for i in rng.choice(len(T), 3000, replace=False):
        V = M.variants(T[i], X[:60]) if M.nth(T[i]) else [(None, ())]
        if not V: continue
        th = V[rng.integers(len(V))][1]; b = M.box(T[i], [lo, lo], [3., 3.], iter(th)); n += 1
        if b: v = M.ev(T[i], X, iter(th)); ok += 1; s = 1e-9 * (1 + max(map(abs, b))); assert np.isfinite(v).all() and v.min() >= b[0] - s and v.max() <= b[1] + s, (M.show(T[i], iter(th)), b, v.min(), v.max())
print(json.dumps(dict(suite="boxcheck", trees=n, accepted=ok)))
F = sorted(glob.glob(os.path.abspath("results") + "/grid_combined_*.jsonl")); sys.path.append(f"{os.environ['WT']}/new"); os.chdir(sys.path[-1])  # the grid worktree of grid_combined.py: data files and loaders
import grid_mae as GM, run_real as R, data_papers as DP
for f in F:
    rows = [json.loads(l) for l in open(f)]; bad = []
    for r in rows:
        if r["suite"] == "real": X, y, _, tr, _, _ = R.split(*DP.load(r["case"])[:2]); X, y = X[tr], y[tr]
        else: X, y = GM.data(r["suite"], r["case"], r["seed"])[:2]
        m = I.Model(X, y, r["rule_noise"]); top, t = RD.parse(r["key"]); it = [(e, None) for e in t]; st = M.State(top, tuple(sorted(t, key=repr)), 0., 0., np.array(r["constants"]))
        if not m.finite([st]): bad.append((r["case"], r["seed"], r["exact"], r.get("mse_in"), r.get("mse_ex"), r["key"][:90]))
    print(json.dumps(dict(suite="finitecheck", grid=rows[0]["suite"], rows=len(rows), rejected=len(bad), exact_rejected=sum(b[2] for b in bad), which=bad)), flush=True)
