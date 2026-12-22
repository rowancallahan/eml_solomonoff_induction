"""model.box / model.finite: the finiteness rule.
(1) box is sound: a tree it accepts is finite and inside the interval at 2000 random points (random grammar trees, constants from their grid, boxes with and without 0).
(2) poles exactly on a cell edge of the halving (both ends, all k / 2^m of the box, one and two copies of the input, touching zeros) are rejected; the same trees with the pole just outside the box are accepted.
(3) the answers of the frozen test (origin/synthesis) that box alone rejected (results/finite_rejections_frozen.jsonl) and two correct competitive-inhibition formulas: false alarms accepted, real poles rejected.
(4) second look: every accepted answer of the frozen test and of the 120 s grid is finite at 200,000 random points, all corners, and where its denominators, ln, sqrt and exp arguments are extreme (minimised over the box).
(5) which stored answers of the 120 s grid (results/grid_combined_*.jsonl, d0c08b9) the rule rejects.      usage: WT=dir python check_finite.py   (WT/new: the grid worktree of grid_combined.py)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, glob, sys, numpy as np
import itertools, subprocess, collections, model as M, infer as I, rand_diag as RD, bench_synth as BS, bench_classic as BC, bench_unified as U; from scipy.optimize import minimize
rng = np.random.default_rng(0); T = I.grammar([0, 1], 2); ok = n = 0
for lo in (-2., 0., .5):
    X = rng.uniform(lo, 3, (2000, 2)); X[:4] = [[lo, lo], [lo, 3], [3, lo], [3, 3]]
    for i in rng.choice(len(T), 3000, replace=False):
        V = M.variants(T[i], X[:60]) if M.nth(T[i]) else [(None, ())]
        if not V: continue
        th = V[rng.integers(len(V))][1]; b = M.box(T[i], [lo, lo], [3., 3.], iter(th)); n += 1
        if b: v = M.ev(T[i], X, iter(th)); ok += 1; s = 1e-9 * (1 + max(map(abs, b))); assert np.isfinite(v).all() and v.min() >= b[0] - s and v.max() <= b[1] + s, (M.show(T[i], iter(th)), b, v.min(), v.max())
print(json.dumps(dict(suite="boxcheck", trees=n, accepted=ok)))
def limits(e, th):  # [(kind, argument tree, its constants)] of every node with a limited domain
    out = []
    def go(e, it):
        c = [next(it)] if M.free(e) else []; A = [go(k, it) for k in M.kids(e)]
        if e[0] in ("ln", "sqrt", "inv", "exp"): out.append((e[0], M.kids(e)[0], A[0]))
        if e[0] in ("div", "eml"): out.append(("inv" if e[0] == "div" else "ln", M.kids(e)[1], A[1]))
        return tuple(c) + tuple(x for a in A for x in a)
    go(e, iter(th)); return out
def points(X, used, n=200000):  # random points of the box and the corners in the inputs used
    lo, hi = X.min(0), X.max(0); Z = rng.uniform(lo, hi, (n if len(lo) <= 40 else n // 10, len(lo))); u = sorted(used)[:10]; C = np.array(list(itertools.product([0, 1], repeat=len(u)))).reshape(-1, len(u)); V = np.tile((lo + hi) / 2, (len(C), 1)); V[:, u] = np.where(C, hi[u], lo[u]); return np.r_[Z, V]
def pole(st, X):  # a violation found by looking at the box itself, else None
    if not st.trees: return None  # the constant model
    lo, hi = X.min(0), X.max(0); Z = points(X, set().union(*[I.xv(e) for e in st.trees]))
    for e, th in st.items():
        for k, a, t in limits(e, th):
            f = lambda z: float(M.ev(a, z[None], iter(t))[0]); v = M.ev(a, Z, iter(t))
            if not np.isfinite(v).all(): return k + " inner"
            b = list(zip(lo, hi)); mn = min([v.min()] + [minimize(f, Z[i], bounds=b).fun for i in np.argsort(v)[:3]]); mx = max([v.max()] + [-minimize(lambda z: -f(z), Z[i], bounds=b).fun for i in np.argsort(-v)[:3]])
            if k == "inv" and mn <= 0 <= mx or k == "ln" and mn <= 0 or k == "sqrt" and mn < 0 or k == "exp" and mx > 700: return f"{k} [{mn:.3g}, {mx:.3g}]"
    p = U.pred(st, Z); return None if np.isfinite(p).all() else "prediction (exp top) not finite"
x, y_ = ("x", 0), ("x", 1); ed = ok = 0
for lo, hi in ((.5, 3.), (0., 1.), (-2., 3.), (.1, .7)):
    P = [lo + (hi - lo) * k / 2 ** m for m in range(8) for k in range(2 ** m + 1)]; out = [lo - 1e-3 * (hi - lo), hi + 1e-3 * (hi - lo)]
    for p, bad in [(p, True) for p in P] + [(p, False) for p in out]:
        T = [(("inv", ("sh", x)), (-p,)), (("div", y_, ("sh", x)), (-p,)), (("ln", ("sh", x)), (-p,)), (("inv", ("sh", ("add", ("sc", x), x))), (-3 * p, 2.)), (("inv", ("sh", ("sub", ("sc", x), x))), (-p, 2.)), (("inv", ("sh", ("add", ("sc", x), ("sq", x)))), (p * p, -2 * p))]
        for e, th in T:
            if e[0] == "ln" and p > hi: continue  # negative argument everywhere
            g = M.finite(e, [lo, 1.], [hi, 2.], th); assert not (bad and g), ("pole accepted", M.show(e, iter(th)), lo, hi, p); ed += bad; ok += (not bad) and g
            assert bad or g or e[-1][0] == "sh" and e[-1][1][0] == "add" and e[-1][1][2][0] == "sq", ("no pole, but rejected", M.show(e, iter(th)), lo, hi, p)  # (x - p)^2 with p just outside: closer to 0 than a cell of 1 / 4096 resolves
print(json.dumps(dict(suite="edgepoles", rejected=ed, outside_accepted=ok)))
def rebuilt(r, X, y): m = I.Model(X, y, r["rule_noise"]); top, t = RD.parse(r["key"]); return m, m.state(top, [(e, None) for e in t])
Q = {(r["seed"], r["arm"]): r for r in map(json.loads, open("results/finite_rejections_frozen.jsonl"))}; R = [json.loads(l) for k in range(4) for l in subprocess.check_output(["git", "show", f"origin/synthesis:results/synth_frozen_{k}.jsonl"], text=True).splitlines()]; n = collections.Counter()
for r in R:
    if r["status"] != "ok" or len(r["key"]) >= 400: continue
    X = BS.data(r["seed"]); m, st = rebuilt(r, X["X"], X["y"]); g = bool(m.finite([st])); q = Q.get((r["seed"], r["arm"]))
    if q: assert g != q["real"], q; n["real pole rejected" if q["real"] else "false alarm accepted"] += 1
    else: assert g; n["accepted before and now"] += 1
    if g: v = pole(st, X["X"]); n["accepted, violation found"] += v is not None; v and print(json.dumps(dict(seed=r["seed"], arm=r["arm"], violation=v, key=r["key"][:100])))
for s in (0, 2):
    name = next(k for k in BC.T if k.startswith("competitive")); X, y = BC.data(name, .01, s)[:2]; m, st = rebuilt(dict(rule_noise="normal", key="div(x1, (c + add(add(c*x1, x2), x1)))"), X, y); assert m.finite([st]) and pole(st, X) is None; n["false alarm accepted"] += 1
print(json.dumps(dict(suite="frozen answers", **n)), flush=True); assert n["false alarm accepted"] == 4 and n["real pole rejected"] == 22
F = sorted(glob.glob(os.path.abspath("results") + "/grid_combined_*.jsonl")); sys.path.append(f"{os.environ['WT']}/new"); os.chdir(sys.path[-1])  # the grid worktree of grid_combined.py: data files and loaders
import grid_mae as GM, run_real as R, data_papers as DP
for f in F:
    rows = [json.loads(l) for l in open(f)]; bad, viol = [], []
    for r in rows:
        if r["suite"] == "real": X, y, _, tr, _, _ = R.split(*DP.load(r["case"])[:2]); X, y = X[tr], y[tr]
        else: X, y = GM.data(r["suite"], r["case"], r["seed"])[:2]
        m = I.Model(X, y, r["rule_noise"]); top, t = RD.parse(r["key"]); it = [(e, None) for e in t]; st = M.State(top, tuple(sorted(t, key=repr)), 0., 0., np.array(r["constants"]))
        if m.finite([st]) and (v := pole(st, X)): viol.append((r["case"], r["seed"], r["exact"], v, r["key"][:90]))
        if not m.finite([st]): bad.append((r["case"], r["seed"], r["exact"], r.get("mse_in"), r.get("mse_ex"), r["key"][:90]))
    print(json.dumps(dict(suite="finitecheck", grid=rows[0]["suite"], rows=len(rows), rejected=len(bad), exact_rejected=sum(b[2] for b in bad), which=bad, accepted_with_violation=viol)), flush=True)
