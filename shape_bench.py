"""Paired comparison of code versions ("arms") at one time limit. The arm = the graph_eml.py / linear.py / bench_unified.py in the current directory.
usage: python shape_bench.py one SUITE CASE SEED REF HOST MAX_GB -> one JSON row
       python shape_bench.py run OUT.jsonl SUITES ARMDIR[,ARMDIR..] REF HOST  -> 4 fits in parallel, resumable, the arms of one data set next to each other
       python shape_bench.py table OUT.jsonl.. [arm pairs A:B ..]
The scored answer is the ONE reported equation: the MAP, or for a linear answer the sparse equation at inclusion > 3/4 (core_linear.sparse), never the posterior mean over graphs.
mse, mae: against the noiseless f at new points, relative to the training median, capped at 1 in the table; no answer = 1. right: refit to the noiseless f to 1e-6, no zero roots, no more roots than the truth has terms (linear truths: exactly the true inputs).
Suites with repeated shapes (fresh seeds 780,000-789,999): rep_prod = 2-5 products x_i x_j + 0-2 linear terms; rep_fn = 2-4 terms ln(x_j) or x_j / (K_j + x_j) (one kind per data set) + 0-2 linear terms."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import json, time, itertools, subprocess, resource, numpy as np
from multiprocessing.pool import ThreadPool
def rep(kind, seed):
    assert 780_000 <= seed < 790_000; r = np.random.default_rng([seed, kind == "rep_fn"]); p, N, snr = (int(r.choice(v)) for v in ((5, 10, 20), (100, 300, 1000), (2, 5, 10))); L, w = [], lambda: r.choice([-1, 1]) * r.uniform(.5, 1.5)
    if kind == "rep_prod": P = list(itertools.combinations(range(p), 2)); L += [lambda X, i=i, j=j: X[:, i] * X[:, j] for i, j in (P[k] for k in r.choice(len(P), r.integers(2, 6), replace=False))]
    else: ln = r.random() < .5; L += [(lambda X, j=j: np.log(X[:, j])) if ln else (lambda X, j=j, K=r.uniform(.3, 2): X[:, j] / (K + X[:, j])) for j in r.choice(p, r.integers(2, 5), replace=False)]
    L += [lambda X, j=j: X[:, j] for j in r.choice(p, r.integers(0, 3), replace=False)]; X, Xt = r.uniform(.2, 3, (N, p)), r.uniform(.2, 3, (2000, p)); c = [w() / g(Xt).std() for g in L]
    f = lambda X: 1 + sum(a * g(X) for a, g in zip(c, L)); return X, f(X) + f(Xt).std() / snr * r.standard_normal(N), "normal", Xt, f(Xt), len(L)
def runs(s):
    import grid_v2 as GV, rand_like as RL
    if s == "linear": import core_linear as CL; return [(c, 700_000 + 10 * i) for i, c in enumerate(CL.CELLS)]
    if s == "linear10": return runs("linear")[::7]
    if s == "random": return [(r["suite"], r["seed"]) for r in map(json.loads, open("results/rand_102_7f6ec0d.jsonl"))]
    if s == "fresh":  # 200 unseen data sets, the mixture of the first 100 development sets x 2, seeds 781,000-781,199
        import bench_odd as BO, bench_classic as BC; r = np.random.default_rng(781); mix = dict(random=52, fair_term=22, nguyen=28, poly=18, rep_fn=34, rep_prod=22, autofe=16, odd=8)
        pick = dict(random=lambda: "rand_classic" if r.random() < 17 / 102 else "rand_rand", fair_term=lambda: str(r.choice(list(BC.T))), nguyen=lambda: f"nguyen{r.integers(1, 13)}", autofe=lambda: str(r.choice(GV.AF)), odd=lambda: str(r.choice(list(BO.TRUTHS))), poly=lambda: "poly", rep_fn=lambda: "rep_fn", rep_prod=lambda: "rep_prod")
        return [(f"{t}:{pick[t]()}", 781_000 + i) for i, t in enumerate(t for t, n in mix.items() for _ in range(n))]
    if s == "noiseless":  # 20 nonlinear random draws without noise, seeds 781,500.. (a linear draw is skipped, the next from 781,520 on takes its place)
        import bench_rand as BR; lin = lambda k: (lambda D: np.abs((A := np.c_[np.ones(2000), D["Xt"]]) @ np.linalg.lstsq(A, D["ft"], rcond=None)[0] - D["ft"]).max() < 1e-6 * np.abs(D["ft"]).max())((BR.rand_classic if k % 6 == 0 else BR.sim_rand)(k))
        return [("rand_classic" if k % 6 == 0 else "rand_rand", k) for k in [k for k in range(781_500, 781_580) if not lin(k)][:20]]
    if s == "fair_term": return [("fair_term", i) for i in range(0, 120, 3)]  # one seed per law
    if s == "poly": return [("poly", k) for k in range(720_000, 720_036)]
    if s in ("rep_prod", "rep_fn"): return [(s, k) for k in range(780_000, 780_040)]
    return GV.jobs(s)
def data(s, c, k):  # -> X, y, noise, new points, noiseless f there, number of true terms (None: unknown), tolerance
    import bench_rand as BR
    if s == "fresh": s, c = c.split(":"); s, k = ("fair_new", k) if s == "fair_term" else (s, k); tol = 1e-6; return *data(s, c, k)[:6], tol  # right = the true structure to 1e-6 in every suite
    if s == "fair_new": import bench_classic as BC; _, f, box = BC.T[c]; lo, hi = np.array(box, float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(box))); b = f(*Z.T).std() / Z[:, 0].std(); X, y, Xt, ft = BC.data(c, .05, k); return X, y + b * X[:, 0], "normal", Xt, ft + b * Xt[:, 0], 2, 1e-6
    if s == "noiseless": D = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k); m = D["meta"]; N = m["N"]; return D["Xt"][:N], D["ft"][:N], "normal", D["Xt"][N:], D["ft"][N:], None if m["fam"] == "law" else max(len(D["terms"]), BR.nroots(D["terms"], 1)), 1e-6
    if s == "random": D = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k); m = D["meta"]; return D["X"], D["y"], BR.FIT[m["noise_family"]], D["Xt"], D["ft"], None if m["fam"] == "law" else max(len(D["terms"]), BR.nroots(D["terms"], 1)), 1e-6
    if s == "fair_term": import rand_like as RL; X, y, Xt, ft, nz, _, _ = RL.cell(c, k); return X, y, nz, Xt, ft, 2, 1e-6
    if s == "poly": import core_poly as CP; D = CP.data(k); return D["X"], D["y"], D["noise"], D["Xt"], D["ft"], len(D["M"]), 1e-6
    if s in ("rep_prod", "rep_fn"): return *rep(c, k), 1e-6
    if s[:6] == "linear": import core_linear as CL; X, y, Xt, _, ft, beta = CL.sim(CL.CELLS[c], k); return X, y, "normal", Xt, ft, set(np.flatnonzero(beta).tolist()), 1e-6
    if s == "linreg": import bench_linreg as BL; X, y, Xt, _, b, g = BL.sim(seed=k, **BL.REGIMES[c]); return X, y, "normal", Xt, 1 + Xt @ b + (g[2] * Xt[:, g[0]] * Xt[:, g[1]] if g else 0), len(np.flatnonzero(b)) + bool(g), 1e-6
    import grid_v2 as GV; T = dict(zip(GV.AF, (3, 4, 4, 4, 4, 1, 1))) | {n: t for n, t in zip(__import__("bench_odd").TRUTHS, (4, 4, 2, 2, 1, 2, 1, 5))}; X, y, nz, Xt, ft, tol = GV.data(s, c, k); return X, y, nz, Xt, ft, T.get(c), tol
def share(s, c, k):  # N x the noise share of var(y) from the generating noise level (< 1: high signal / noise), None if the noise has no single level
    s, c = c.split(":"); import bench_rand as BR; X, y, nz, Xt, ft, T, tol = data("fresh", f"{s}:{c}", k); N = len(y); r = lambda l, f: l * l * np.mean(f ** 2) / (np.var(f) + l * l * np.mean(f ** 2)); q = lambda z: 1 / (1 + z * z)
    if s == "random": z = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k)["meta"]["snr"]; return None if z == "shape5" else N * q(float(z))
    if s == "poly": import core_poly as CP; return N * q(CP.data(k)["meta"]["snr"])
    if s in ("rep_prod", "rep_fn"): g = np.random.default_rng([k, s == "rep_fn"]); z = [int(g.choice(v)) for v in ((5, 10, 20), (100, 300, 1000), (2, 5, 10))]; assert z[1] == N; return N * q(z[2])
    if s == "autofe": return N * q(5.)
    if s == "fair_term": import bench_classic as BC; b = np.array(BC.T[c][2], float).T; f = BC.T[c][1](*np.random.default_rng(5).uniform(*b, (20000, b.shape[1])).T); e = .0025 * np.mean(f ** 2); return N * e / (np.var(ft) + e)
    return N * r(.01 if s == "nguyen" else .05, ft)
def one(s, c, k, ref, F, gb):
    import bench_unified as U, graph_eml as G; X, y, nz, Xt, ft, T, tol = data(s, c, k); t = time.time(); g, d = U.fit(X, y, nz, seed=k % 1000, budget=.92 * ref * F, max_gb=gb); raw = time.time() - t; st, m = d["st"], d["m"]; f = getattr(m, "linear", None)
    if f and m.beta: import core_linear as CL; S = sorted(f["support"].tolist()); a, b = CL.sparse(f, S); mu = a + Xt @ b; trees = [("x", j) for j in S]; key = " + ".join(f"x{j + 1}" for j in S)
    else: mu, trees, key = U.pred(st, Xt), st.trees, U.key(st)
    lin = all(e[0] == "x" for e in trees) and not (st.top and not (f and m.beta)); V = {e[1] for e in trees} if lin else None; ok = np.isfinite(mu).all(); med = np.median(y)
    if f and m.beta: A = np.c_[np.ones(len(Xt)), Xt[:, S]]; right = bool(np.abs(A @ np.linalg.lstsq(A, ft, rcond=None)[0] - ft).max() < tol * np.abs(ft).max())
    else: right = bool(np.abs(mu - ft).max() < tol * np.abs(ft).max()) if s == "nguyen" else bool(U.check(d, Xt, ft, tol)[0])
    if isinstance(T, set): right, T = V == T, len(T)
    print(json.dumps(dict(secs=round(raw / F, 1), mse=float(((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean()) if ok else 1., mae=float(np.abs(mu - ft).mean() / np.abs(med - ft).mean()) if ok else 1., right=right and (T is None or len(trees) <= T or s == "nguyen"), K=len(trees), T=T,
                          nodes=sum(len(G.nodes(e)) for e in trees) + 2 * (st.top if not lin else 0), linear=bool(lin), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, noise=d["noise"], lp=round(float(st.lp), 2), key=key[:400], sweeps=d["sweeps"], extra=dict(getattr(m, "info", {}))), default=lambda o: o.item()))
def go(a):
    arm, s, c, k, ref, F = a; t = time.time(); p = subprocess.run(["bash", "-c", f'ulimit -v 7000000; exec timeout -s KILL {int(1.5 * ref * F + 60)} "$@"', "_", sys.executable, "shape_bench.py", "one", s, c, str(k), str(ref), str(F), "3.5"], capture_output=True, text=True, cwd=arm)
    return dict(arm=os.path.basename(arm.rstrip("/")), suite=s, case=c, seed=k, ref=ref, host=F) | (json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(status="oom" if "Memory" in p.stderr else "timeout" if p.returncode in (124, 137, -9) else "crash: " + p.stderr[-400:], secs=round((time.time() - t) / F, 1), mse=1., mae=1., right=False))
def run(out, suites, arms, ref, F):
    done = {(r["arm"], r["suite"], r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); J = [(s, *j) for s in suites.split(",") for j in runs(s)]; J = [J[i] for i in np.random.default_rng(0).permutation(len(J))][:int(os.environ.get("LIMIT", 10 ** 6))]  # random order: every prefix is a fair sample
    J = [(a, *j, float(ref), float(F)) for j in J for a in arms.split(",") if (os.path.basename(a), *j) not in done]; print(len(J), "runs", flush=True)
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(out, "a") as f:
        for r in P.imap_unordered(go, J, chunksize=1): f.write(json.dumps(r) + "\n"); f.flush()
def table(*A):
    R = {}; [R.setdefault((r["suite"], r["case"], r["seed"]), {}).__setitem__(r["arm"], r) for p in A if ":" not in p for r in map(json.loads, open(p))]; arms = sorted({a for v in R.values() for a in v}); pairs = [p.split(":") for p in A if ":" in p]; R = {k: v for k, v in R.items() if len(v) == len(arms)}
    print("| suite | n | arm | mse | median mse | mae | right | no answer | extra roots | roots | nodes | s |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in [*sorted({k[0] for k in R}), "all"]:
        V = [v for k, v in R.items() if s in ("all", k[0])]
        for a in arms:
            r = [v[a] for v in V]; o = [x for x in r if "K" in x]; e = [max(0, x["K"] - x["T"]) for x in o if x["T"] is not None]; q = lambda k: np.minimum([x[k] for x in r], 1)
            print(f"| {s} | {len(r)} | {a} | {q('mse').mean():.4f} | {np.median(q('mse')):.4f} | {q('mae').mean():.4f} | {sum(x['right'] for x in r)} | {len(r) - len(o)} | {np.mean(e) if e else 0:.2f} | {np.mean([x['K'] for x in o]):.2f} | {np.mean([x['nodes'] for x in o]):.1f} | {np.median([x['secs'] for x in r]):.0f} |")
    for a, b in pairs:  # paired: b against a
        for s in [*sorted({k[0] for k in R}), "all"]:
            V = [v for k, v in R.items() if s in ("all", k[0])]; d = {k: np.array([min(v[b][k], 1) - min(v[a][k], 1) for v in V]) for k in ("mse", "mae")}; lo, hi = np.quantile(d["mse"][np.random.default_rng(0).integers(len(V), size=(4000, len(V)))].mean(1), [.025, .975]); g = sum(v[b]["right"] > v[a]["right"] for v in V); l = sum(v[b]["right"] < v[a]["right"] for v in V)
            print(f"{b} - {a} {s}: mse {d['mse'].mean():+.4f} [{lo:+.4f}, {hi:+.4f}], mae {d['mae'].mean():+.4f}, lower / higher mse {np.sum(d['mse'] < -1e-4)} / {np.sum(d['mse'] > 1e-4)}, right gained / lost {g} / {l}")
if __name__ == "__main__":
    if sys.argv[1] == "one": one(*sys.argv[2:4], int(sys.argv[4]), *map(float, sys.argv[5:8]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
