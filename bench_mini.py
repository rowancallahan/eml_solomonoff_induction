"""Surrogate loop for proposal / initialisation variants: a fixed mini-set (40 rand-bench DEV draws, 20 classic laws), a hard 30 s budget per case, 4 processes.
usage: python bench_mini.py VARIANT [BUDGET [A B]] > results/mini_VARIANT.jsonl   (VARIANT: base | a neural_hook variant; A B: another DEV range);  python bench_mini.py table V1 V2 ...
Row: strict / numeric recovery of the best scored state at the deadline, its exact lp, and the trace [(seconds, best lp)] (time-to-MAP = first time within .5 nat of the best lp of any variant)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool as Pool
import graph_eml as G, bench_unified as U, bench_classic as BC, bench_rand as BR
CL = list(BC.T)[::2]  # 20 of the 40 laws, fixed before any run
assert len(CL) == 20; MINI = [("rand", s) for s in range(50000, 50040)] + [("classic", n) for n in CL]

def deep(n=40):  # held-out PRIOR tasks (the net's own distribution) with a root of depth >= 3, <= 3 roots, N <= 500: the net's best case; judged by the exact lp only
    import prior_data as P; s, out = P.BASE + 150_000_000, []
    while len(out) < n: X, _, _, _, R = P.task(s); (max(map(P.depth, R)) >= 3 and len(R) <= 3 and len(X) <= 500) and out.append(s); s += 1
    return out
def case(i, var, bud):  # one process per case: the deadline is enforced inside Model.state (every score passes there), then it reports and exits; a crash leaves no row
    suite, k = MINI[i] if i < 10 ** 6 else ("rand", i - 10 ** 6) if i < 10 ** 9 else ("deep", i)
    if suite == "deep": import prior_data as P; X, y, nz, _, _ = P.task(k); Xt, ft, nt, fam, seed = X, y, 99, "deep", 0
    elif suite == "rand": Z = BR.draw(k); X, y, Xt, ft, nz, nt, fam, seed = Z["X"], Z["y"], Z["Xt"], Z["ft"], BR.FIT[Z["meta"]["noise_family"]], len(Z["terms"]), Z["meta"]["fam"], k
    else: X, y, Xt, ft = BC.data(k, .01, 0); nz, nt, fam, seed = "normal", 99, "classic", 0
    if ":" in var: import neural_hook as H; var[:4] == "none" or H.net(var.split(":")[0])  # loading time is not counted, inference is
    t0, tr, best, S0, on = time.time(), [], [None], G.Model.state, [True]; dep = lambda e: 1 + max(map(dep, G.kids(e))) if G.kids(e) else 0
    def end(m):
        on[0] = False; secs = time.time() - t0; st = m.polish(best[0]); ok, info = U.check(dict(st=st, m=m), Xt, ft, 1e-6); strict = bool(ok and (fam in ("law", "classic") or len(st.trees) <= nt))
        U.emit(dict(suite=suite, case=k, var=var, fam=fam, N=len(X), p=X.shape[1], strict=strict, numeric=bool(info and info["maxerr"] < .01), lp=float(st.lp), K=len(st.trees), depth=max([0] + [dep(e) for e in st.trees]), key=U.key(st)[:200], n=len(m.cache), secs=round(secs, 1), done=secs < bud, tr=tr)); os._exit(0)
    def state(m, top, items):
        st = S0(m, top, items)
        if on[0]:
            if np.isfinite(st.lp) and (best[0] is None or st.lp > best[0].lp + 1e-9): best[0] = st; tr.append((round(time.time() - t0, 2), round(float(st.lp), 2)))
            if time.time() - t0 > bud: end(m)
        return st
    G.Model.state = state; end((G.fast(X, y, nz, seed=seed + 7 * (var == "base2")) if ":" not in var else H.fast(X, y, nz, seed, var))[0])  # base2: A/A control, another chain seed

def job(a):
    i, var, bud = a; r = subprocess.run([sys.executable, "bench_mini.py", "one", str(i), var, str(bud)], capture_output=True, text=True); sys.stderr.write(r.stderr)
    return r.stdout.strip() or json.dumps(dict(suite=MINI[i][0] if i < 10 ** 6 else "rand", case=MINI[i][1] if i < 10 ** 6 else i, var=var, strict=False, numeric=False, lp=None, tr=[], crash=True))

def table(vs):
    R = {v: {(r["suite"], r["case"]): r for r in map(json.loads, open(f"results/mini_{v}.jsonl"))} for v in vs}; K = set.intersection(*[set(R[v]) for v in vs]); best = {k: max([R[v][k]["lp"] or -1e300 for v in vs]) for k in K}
    print("cases", len(K), "| variant: strict rand / classic, numeric, at the best lp (.5 nat), median time to it (all cases; unreached = 1.5 x budget), mean lp gap (cap 50), wins / losses in lp vs the first, crashes")
    for v in vs:
        t = {k: next((a for a, l in R[v][k]["tr"] if l > best[k] - .5), 45.) for k in K}; g = lambda s, f: sum(R[v][k][f] for k in K if k[0] == s); L = {k: R[v][k]["lp"] or -1e300 for k in K}; L0 = {k: R[vs[0]][k]["lp"] or -1e300 for k in K}
        print(f"{v:14s} {g('rand', 'strict'):3d} / {g('classic', 'strict'):2d}  num {g('rand', 'numeric') + g('classic', 'numeric'):3d}  best {sum(L[k] > best[k] - .5 for k in K):3d}  t {np.median(list(t.values())):5.1f} mean {np.mean(list(t.values())):5.1f}  gap {np.mean([min(best[k] - L[k], 50) for k in K]):5.2f}  +{sum(L[k] > L0[k] + .5 for k in K)} -{sum(L[k] < L0[k] - .5 for k in K)}  crash {sum('crash' in R[v][k] for k in K)}")

if __name__ == "__main__":
    if sys.argv[1] == "table": table(sys.argv[2:])
    elif sys.argv[1] == "one": case(int(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
    else:
        var, bud = sys.argv[1], float((sys.argv + [30])[2]); I = range(60) if len(sys.argv) < 4 else deep() if sys.argv[3] == "deep" else [10 ** 6 + s for s in range(int(sys.argv[3]), int(sys.argv[4]))]
        with Pool(4) as po: [print(r, flush=True) for r in po.imap_unordered(job, [(i, var, bud) for i in I])]
