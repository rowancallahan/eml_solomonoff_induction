"""Idea C2 (notes/ideas.md, branch ideas): deflate the reported structure mass by a Good-Turing estimate of the mass never scored [good1953population, clyde2011bas]. notes/unseen_mass.md
usage: python unseen_mass.py run EV classic|rand K N >> results/unseen_EV_SUITE.jsonl   (EV: gN | zs; cases K, K+N, ...; one process per case, 120 s limit);  python unseen_mass.py report
Row: state mass, merged mass (snapped + free forms of one structure), recovered, and the cold chains' visits per sweep as structure ids (0 = the reported one), second half of each trace.
Estimators, fixed before any run (U = estimated unseen mass; reported mass = merged x (1 - U)):
  GT sweep: visits pooled over chains, thinned to every 5th sweep, U = (structures seen once) / visits;   GT chain: a chain is the unit (independent starts), U = (structures seen by exactly one chain) / (chain, structure) pairs."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, subprocess, numpy as np
from collections import Counter
from multiprocessing.pool import ThreadPool
THIN, EDGES = 5, [0, .2, .4, .6, .8, .95, 1.0001]

def cases(suite):
    import bench_classic as BC
    return [(n, l, s) for n in BC.T for l in (.01, .05) for s in (0, 1, 2)] if suite == "classic" else list(range(50000, 50040))  # DEV

def one(ev, suite, i):
    import graph_eml as G, bench_unified as U, bench_classic as BC, calib_mass as CM; from scipy.special import logsumexp
    c = cases(suite)[i]; G.Model.lev = CM.lev_zs if ev == "zs" else CM.LEV0; fam = lambda s: (s.top, tuple(sorted(map(repr, map(G.skel, s.trees)))))
    if suite == "classic": (X, y, Xt, ft), nz, nt, seed = BC.data(*c), "normal", 99, c[2]
    else: import bench_rand as BR; Z = BR.draw(c); X, y, Xt, ft, nz, nt, seed = Z["X"], Z["y"], Z["Xt"], Z["ft"], BR.FIT[Z["meta"]["noise_family"]], 99 if Z["meta"]["fam"] == "law" else len(Z["terms"]), c
    r = U.fit1(X, y, nz, seed=seed); m, st = r["m"], r["st"]; ok = bool(U.check(r, Xt, ft, 1e-6)[0] and len(st.trees) <= nt); S = [s for s in m.cache.values() if np.isfinite(s.lp)]; ids = {fam(st): 0}
    V = [[ids.setdefault(fam(s), len(ids)) for s in t[len(t) // 2:]] for t in m.trace]; M = float(np.exp(logsumexp([s.lp for s in S if fam(s) == fam(st)]) - logsumexp([s.lp for s in S])))
    U.emit(dict(suite=suite, case=c, ev=ev, noise=nz, recovered=ok, mass=min(r["mass"], 1.), merged=min(M, 1.), visits=V, key=U.key(st)[:120], n_scored=len(S), expanded=m.expanded, secs=round(r["secs"], 1)))

def run(ev, suite, k, n):
    def job(i):
        r = subprocess.run(["timeout", "120", sys.executable, __file__, "one", ev, suite, str(i)], capture_output=True, text=True); sys.stderr.write(r.stderr[-300:])
        return r.stdout.strip() or json.dumps(dict(suite=suite, case=cases(suite)[i], ev=ev, failed=r.returncode))
    with ThreadPool(4) as p: [print(x, flush=True) for x in p.imap_unordered(job, range(int(k), len(cases(suite)), int(n)))]

def gt_sweep(V): c = Counter(x for v in V for x in v[::-THIN]); return sum(k == 1 for k in c.values()) / sum(c.values())
def gt_chain(V): c = Counter(x for v in V for x in set(v)); return sum(k == 1 for k in c.values()) / sum(c.values())
def ece(m, y): b = np.digitize(m, EDGES); return sum(abs(m[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in set(b))

def report():
    rng = np.random.default_rng(0)
    for suite in ("classic", "rand"):
        for ev in ("gN", "zs"):
            A = [json.loads(l) for l in open(f"results/unseen_{ev}_{suite}.jsonl")]; assert len(A) == len(cases(suite)) == len({str(r["case"]) for r in A}); R = [r for r in A if "failed" not in r]
            y = np.array([r["recovered"] for r in R], float); g = np.array([str(r["case"][0]) if suite == "classic" else str(r["case"]) for r in R]); m = {k: np.array([r[k] for r in R]) for k in ("mass", "merged")}; U = {n: np.array([f(r["visits"]) for r in R]) for n, f in (("GT sweep", gt_sweep), ("GT chain", gt_chain))}
            P = {"state": m["mass"], "merged": m["merged"], **{f"merged + {n}": m["merged"] * (1 - u) for n, u in U.items()}}; top = m["merged"] >= .95; G_ = sorted(set(g)); I = {t: np.flatnonzero(g == t) for t in G_}
            print(f"\n{suite}, {ev}: {len(R)} runs ({len(A) - len(R)} failed: {dict(Counter(r['failed'] for r in A if 'failed' in r))}), recovered {y.mean():.3f}\n| mass | mean | Brier | Brier - merged (90% bootstrap over cases/targets) | ECE | bin >= .95: reported -> recovered (n) | the {top.sum()} runs with merged >= .95: reported (recovered {y[top].mean():.3f}) |\n|---|---|---|---|---|---|---|")
            for n, p in P.items():
                d = (p - y) ** 2 - (P["merged"] - y) ** 2; B = [d[np.concatenate([I[t] for t in rng.choice(G_, len(G_))])].mean() for _ in range(2000)]; t = p >= .95
                print(f"| {n} | {p.mean():.3f} | {np.mean((p - y) ** 2):.3f} | {d.mean():+.3f} [{np.quantile(B, .05):+.3f}, {np.quantile(B, .95):+.3f}] | {ece(p, y):.3f} | {p[t].mean():.3f} -> {y[t].mean():.3f} ({t.sum()}) | {p[top].mean():.3f} |")
            for n, u in U.items(): print(f"{n}: mean U {u.mean():.3f}; top runs: recovered {u[top & (y == 1)].mean():.3f}, NOT recovered {u[top & (y == 0)].mean():.3f} (n = {int((top & (y == 0)).sum())}); U = 0 in {int((u[top & (y == 0)] == 0).sum())} of those")

def flag():  # EXPLORATORY (added after the report): does U separate wrong from right answers, against plain visit share of the reported structure? AUC of "right"
    auc = lambda s, y: np.mean([(a > b) + .5 * (a == b) for a in s[y == 1] for b in s[y == 0]])
    for ev in ("gN", "zs"):
        R = [json.loads(l) for l in open(f"results/unseen_{ev}_classic.jsonl")]; y = np.array([r["recovered"] for r in R]).astype(int); M = np.array([r["merged"] for r in R]); T = M >= .95; vs = np.array([np.mean([x == 0 for v in r["visits"] for x in v]) for r in R])
        Q = {"merged mass": M, "-U sweep": -np.array([gt_sweep(r["visits"]) for r in R]), "-U chain": -np.array([gt_chain(r["visits"]) for r in R]), "visit share": vs, "chains that visit it": np.array([np.mean([0 in v for v in r["visits"]]) for r in R])}
        print(ev, "all runs:", {k: round(float(auc(q, y)), 3) for k, q in Q.items()}, "| merged >= .95:", {k: round(float(auc(q[T], y[T])), 3) for k, q in Q.items()}, "wrong ones:", Counter(r["case"][0][:14] for r, t in zip(R, T) if t and not r["recovered"]))

if __name__ == "__main__": dict(flag=flag, one=lambda e, s, i: one(e, s, int(i)), run=run, report=report)[sys.argv[1]](*sys.argv[2:])
