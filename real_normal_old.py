"""The check of real_normal.py on the OLDER measured sets: folds where our stored fit chose lognormal, fitted again by the present code (a331ec8, 120 reference seconds). ONE fit gives both answers: bench_unified.fit runs normal noise on half the budget, then lognormal on what is left; `now` = the one with the higher evidence, `normal` = the normal one. So both have the same host, time and data. Mark: notes/real_more_results.md, before the run.
usage: HOST=.. WT=.. python real_normal_old.py run -> results/real_normal/old-HOST.jsonl; python real_normal_old.py report"""
import os, sys, json, glob, collections; os.environ["OLD"] = "1"; os.environ.pop("MORE", None)
import real_new as D, real_cv as C, numpy as np; from real_table import SIM
cv = C.split; C.split = lambda n, s: cv(n, s) if n in C.NAMES else D.split(n, s)
def both(X, y, B):
    import bench_unified as U; a, b = U.fit(X, y, "normal", budget=.92 * B); f = lambda r: (lambda Z: U.pred(r["st"], Z), dict(key=U.key(r["st"]), v=r["st"].v.tolist(), noise=r["noise"], lp=float(r["st"].lp), logZ=r["logZ"], K=len(r["st"].trees), secs=r["secs"])); return {"normal": f(a), "now": f(b)}
C.both = both; C.__file__ = os.path.abspath(__file__); OUT = "results/real_normal"
def stored():
    first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); R = {}
    for d in ("real_cv", "real_new"):
        for f in sorted(glob.glob(f"results/{d}/*.jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f)):
            for r in map(json.loads, open(f)):
                if r["split"][0] == "f" and r["dataset"] not in SIM: R.setdefault((r["dataset"], r["split"], r["method"]), r)
    return R
def folds(): return sorted(((n, s) for (n, s, m), r in stored().items() if m == "ours" and r["out"]["ours"]["noise"] == "lognormal"), key=lambda k: (k[1], k[0]))
def run():
    from multiprocessing.pool import ThreadPool; import subprocess; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    f = f"{OUT}/old-{os.environ['HOST']}.jsonl"; done = {(r["dataset"], r["split"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set(); J = [k for k in folds() if k not in done]
    with ThreadPool(4) as P, open(f, "a") as o:
        F = C.cal(P); print("host factor", round(F, 3), len(J), "fits", flush=True)
        for r in P.imap_unordered(C.go, [(n, s, "both", F) for n, s in J]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["dataset"], r["split"], r["secs_raw"], r["status"], flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
def report():
    sys.path.append("audit"); import posterior as P; R = stored(); N = {(r["dataset"], r["split"]): r for f in glob.glob(f"{OUT}/old-*.jsonl") for r in map(json.loads, open(f))}; assert set(N) == set(folds()) and all(r["status"] == "ok" for r in N.values()); S = sorted({n for n, _ in N}); E = {}
    for n in S:
        A, B = collections.Counter(), collections.Counter()
        for k in range(5):
            s = f"f{k}"; X, y, Z, z = C.split(n, s); q = {m: R[n, s, a]["out"][o]["pred"] for m, a, o in (("stored", "ours", "ours"), ("operon", "operon", "operon_mdl"), ("pysr", "pysr", "pysr_pick"))}; q |= {m: N[n, s]["out"][m]["pred"] if (n, s) in N else q["stored"] for m in ("now", "normal")}; b2, b1 = ((z - y.mean()) ** 2).sum(), np.abs(z - np.median(y)).sum(); B[2] += b2; B[1] += b1
            for m, v in q.items(): v = np.array(v, float); ok = np.isfinite(v).all(); A[m, 2] += ((v - z) ** 2).sum() if ok else b2; A[m, 1] += np.abs(v - z).sum() if ok else b1
        E[n] = {k: v / B[k[1]] for k, v in A.items()}
    c = lambda m, q: np.array([min(1., E[n][m, q]) for n in S]); show = lambda d: (lambda v: f"{v[0]:+.3f} | {v[1]:+.3f} to {v[2]:+.3f} | {v[3]:+.3f} to {v[4]:+.3f}")(np.percentile(P.error(d), [50, 10, 90, 2.5, 97.5]))
    print(f"{len(N)} folds, {len(S)} sets; lognormal chosen again in {sum(r['out']['now']['noise'] == 'lognormal' for r in N.values())}\n\n| error | sets | now | normal | Operon | PySR | stored | gain of normal | 80% | 95% |\n|---|---|---|---|---|---|---|---|---|---|")
    for q, t in ((2, "squared"), (1, "absolute")):
        d = c("now", q) - c("normal", q); o = np.argsort(-np.abs(d)); print(f"| {t} | all | " + " | ".join(f"{c(m, q).mean():.3f}" for m in ("now", "normal", "operon", "pysr", "stored")) + f" | {show(d)} |"); print(f"| {t} | without the two that move most ({S[o[0]]}, {S[o[1]]}) | {np.delete(c('now', q), o[:2]).mean():.3f} | {np.delete(c('normal', q), o[:2]).mean():.3f} | | | | {show(np.delete(d, o[:2]))} |")
    d = c("now", 2) - c("normal", 2); print(f"\nnormal better by > .01: {(d > .01).sum()}, worse: {(d < -.01).sum()}\n\n| set | folds | squared: now | normal | absolute: now | normal |\n|---|---|---|---|---|---|"); [print(f"| {S[i]} | {sum(k[0] == S[i] for k in N)} | " + " | ".join(f"{E[S[i]][m, q]:.3g}" for q in (2, 1) for m in ("now", "normal")) + " |") for i in np.argsort(-d)]
if __name__ == "__main__": C.one(*sys.argv[2:5], float(sys.argv[5])) if sys.argv[1] == "one" else globals()[sys.argv[1]]()
