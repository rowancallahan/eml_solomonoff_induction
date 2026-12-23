"""Does the choice of lognormal noise cost squared error? The folds of the added real sets where our fit chose lognormal, refitted by the same code (a331ec8) with NORMAL noise only, at the half budget each noise model gets now. Mark: notes/real_more_results.md, written before the run.
usage: MORE=1 HOST=.. WT=.. python real_normal.py run -> results/real_normal/HOST.jsonl (resumable, 4 processes); python real_normal.py report"""
import os, sys, json, glob, collections; os.environ["MORE"] = "1"
import real_new as D, real_cv as C, numpy as np
def normal(X, y, B):
    import bench_unified as U; r = U.fit1(X, y, "normal", budget=.46 * B); st = r["st"]
    return {"normal": (lambda Z: U.pred(st, Z), dict(key=U.key(st), lp=float(st.lp), logZ=r["logZ"], K=len(st.trees), sweeps=r["sweeps"], expanded=bool(r["expanded"]), n_scored=r["n_scored"], fit=U.pred(st, X).tolist()))}
C.normal = normal; C.__file__ = os.path.abspath(__file__); OUT = "results/real_normal"
def rows(m): return {(r["dataset"], r["split"]): r for f in sorted(glob.glob("results/real_more/*.jsonl")) for r in map(json.loads, open(f)) if r["method"] == m}
def run():
    from multiprocessing.pool import ThreadPool; import subprocess; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    os.makedirs(OUT, exist_ok=True); f = f"{OUT}/{os.environ['HOST']}.jsonl"; done = {(r["dataset"], r["split"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set(); J = sorted((k for k, r in rows("ours").items() if r["out"]["ours"]["noise"] == "lognormal" and k not in done), key=lambda k: (k[1], k[0]))
    with ThreadPool(4) as P, open(f, "a") as o:
        F = C.cal(P); print("host factor", round(F, 3), len(J), "fits", flush=True)
        for r in P.imap_unordered(C.go, [(n, s, "normal", F) for n, s in J]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["dataset"], r["split"], r["secs_raw"], r["status"], flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
def report():
    sys.path.append("audit"); import posterior as P; A = rows("ours"); N = {(r["dataset"], r["split"]): r for f in glob.glob(f"{OUT}/*.jsonl") for r in map(json.loads, open(f))}; O, Y = rows("operon"), rows("pysr"); assert all(r["status"] == "ok" for r in N.values()); S = sorted({n for n, _ in N}); assert set(N) == {k for k, r in A.items() if r["out"]["ours"]["noise"] == "lognormal"}
    E = {n: collections.Counter() for n in S}; W = collections.defaultdict(list); kinds = ("ours", "normal", "operon", "pysr")
    for n in S:
        B = collections.Counter()
        for k in range(5):
            s = f"f{k}"; X, y, Z, z = D.split(n, s); a = A[n, s]["out"]["ours"]; p = dict(ours=a["pred"], normal=(N[n, s]["out"]["normal"] if (n, s) in N else a)["pred"], operon=O[n, s]["out"]["operon_mdl"]["pred"], pysr=Y[n, s]["out"]["pysr_pick"]["pred"]); b2, b1 = (z - y.mean()) ** 2, np.abs(z - np.median(y)); B[2] += b2.sum(); B[1] += b1.sum(); e = {}
            for m, v in p.items(): v = np.array(v, float); ok = np.isfinite(v).all(); e[m] = (v - z) ** 2 if ok else b2; E[n][m, 2] += e[m].sum(); E[n][m, 1] += np.abs(v - z).sum() if ok else b1.sum()
            if (n, s) in N: j = int(np.argmax(e["ours"])); W["lognormal"].append(e["ours"].max() / e["ours"].sum()); W["normal"].append(e["normal"].max() / e["normal"].sum()); W["over"].append(np.array(p["ours"], float)[j] > z[j]); d = e["ours"] - e["operon"]; W["loss"].append((n, s, d.sum() / b2.sum(), d.max() / b2.sum(), bool(np.array(p["ours"], float)[int(np.argmax(d))] > z[int(np.argmax(d))])))
        for (m, q) in E[n]: E[n][m, q] /= B[q]
    c = lambda m, q: np.array([min(1., E[n][m, q]) for n in S]); print(f"{len(N)} folds refitted, {len(S)} sets\n\n| error | as now | normal noise in those folds | Operon | PySR | gain of normal | 80% | 95% |\n|---|---|---|---|---|---|---|---|")
    for q, t in ((2, "squared"), (1, "absolute")): z = P.error(c("ours", q) - c("normal", q)); v = np.percentile(z, [50, 10, 90, 2.5, 97.5]); print(f"| {t} | " + " | ".join(f"{c(m, q).mean():.3f}" for m in kinds) + f" | {v[0]:+.3f} | {v[1]:+.3f} to {v[2]:+.3f} | {v[3]:+.3f} to {v[4]:+.3f} |")
    print(f"\nlargest row's share of a fold's squared error, median (90% point): lognormal {np.median(W['lognormal']):.0%} ({np.percentile(W['lognormal'], 90):.0%}), normal {np.median(W['normal']):.0%} ({np.percentile(W['normal'], 90):.0%}); that row predicted too high in {np.mean(W['over']):.0%} of the lognormal folds")
    L = [w for w in W["loss"] if w[2] > .01]; print(f"folds that lose more than .01 to Operon: {len(L)} of {len(W['loss'])}; one row makes at least half of the loss in {sum(w[3] >= .5 * w[2] for w in L)}, and there the prediction is too high in {sum(w[4] for w in L if w[3] >= .5 * w[2])}; share of the worst row, median {np.median([min(1, w[3] / w[2]) for w in L]):.0%}; folds where removing one row turns the loss into none: {sum(w[3] >= w[2] for w in L)}")
    print("\n| set | folds | squared: now | normal | Operon | absolute: now | normal | Operon |\n|---|---|---|---|---|---|---|---|"); [print(f"| {n} | {sum(k[0] == n for k in N)} | " + " | ".join(f"{E[n][m, q]:.3g}" for q in (2, 1) for m in ("ours", "normal", "operon")) + " |") for n in sorted(S, key=lambda n: min(1, E[n]["normal", 2]) - min(1, E[n]["ours", 2]))]
if __name__ == "__main__": C.one(*sys.argv[2:5], float(sys.argv[5])) if sys.argv[1] == "one" else globals()[sys.argv[1]]()
