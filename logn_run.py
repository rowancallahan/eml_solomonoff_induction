"""Harm of fitting NORMAL noise only, against the present choice between normal and lognormal by evidence, on sets with known laws. One fit (a331ec8, 120 reference seconds) gives both answers, as in real_normal_old.py. Marks: notes/lognormal_harm.md.
Blocks: logn = family_logn.py, 843,000-843,199 (lognormal noise is true); norm = sets of family.py with y > 0 (normal noise is true), chosen by y only from 810,000-810,299 and 811,500-811,999.   usage: HOST=.. WT=.. FAMILY_DIR=.. python logn_run.py run [k/n] -> results/logn/HOST.jsonl; python logn_run.py report"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, glob, subprocess, time, collections, numpy as np; sys.path.append(os.environ["FAMILY_DIR"])
import family, family_logn
def draw(s): return (family_logn if s in family_logn.BLOCK else family).draw(s)
def seeds(): return list(family_logn.BLOCK) + [s for s in [*range(810_000, 810_300), *range(811_500, 812_000)] if family.draw(s)["y"].min() > 0]
def one(s, B):
    np.seterr(all="ignore"); import bench_unified as U, bench_suites as BS; D = draw(s); X = D["X"]; t = time.time(); a, b = U.fit(X, D["y"], "normal", budget=.92 * B); f = lambda r: dict(expr=BS.equation(r["st"], X.shape[1]), noise=r["noise"], lp=float(r["st"].lp), logZ=r["logZ"], K=len(r["st"].trees)); print("ROW " + json.dumps(dict(seed=s, secs_raw=round(time.time() - t, 1), normal=f(a), now=f(b))))
def go(a):
    s, F = a; p = subprocess.run(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {int(180 * F) + 400} "$@"', "_", sys.executable, "-W", "ignore", __file__, "one", str(s), str(120 * F)], capture_output=True, text=True); return dict(seed=s, host_factor=round(F, 3), status="ok" if p.returncode == 0 else f"exit {p.returncode}: {p.stderr[-300:]}") | (json.loads(p.stdout.split("ROW ")[1]) if p.returncode == 0 else {})
def run(k="0/1"):
    import real_cv as C; from multiprocessing.pool import ThreadPool; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    a, b = map(int, k.split("/")); os.makedirs("results/logn", exist_ok=True); f = f"results/logn/{os.environ['HOST']}.jsonl"; done = {json.loads(l)["seed"] for l in open(f)} if os.path.exists(f) else set()
    with ThreadPool(4) as P, open(f, "a") as o:
        F = C.cal(P); J = [s for s in seeds()[a::b] if s not in done]; print("host factor", round(F, 3), len(J), "fits", flush=True)
        for r in P.imap_unordered(go, [(s, F) for s in J]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["seed"], r.get("secs_raw"), r["status"][:200], flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
def grade(r):
    logn = r["seed"] in family_logn.BLOCK; os.environ["FAMILY"] = "family_logn" if logn else "family"; np.seterr(all="ignore"); import family_grade as G, new_law_run as W, sympy as sp; D = draw(r["seed"]); M = D["meta"]; xs = G.syms(M["p"]); q = M.get("mean", 1.); o = dict(seed=r["seed"], side="lognormal" if logn else "normal", cell=M["cell"], half=M.get("half", ""), s=M.get("s"), chosen=r["now"]["noise"] if r["status"] == "ok" else "")
    for m in ("now", "normal"):
        if r["status"] != "ok": o |= {f"{m}_right": False} | {f"{m}_{t}_{e}_{b}": 1. for t in ("mean", "median") for e in ("sq", "abs") for b in ("in", "ex")}; continue
        t = r[m]["expr"]; o[f"{m}_right"] = bool(G.grade(t, D)["right"]); e = W.parse(t, "", xs); J = sorted(xs.index(v) for v in e.free_symbols); g = sp.lambdify([xs[j] for j in J], e, ["numpy", "scipy"])
        for b, X, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
            v = np.broadcast_to(np.asarray(g(*X[:, J].T)), f.shape); ok = np.isrealobj(v) and np.isfinite(v).all()
            for n, z in (("mean", f * q), ("median", f)): o[f"{m}_{n}_sq_{b}"] = min(1., float(((v - z) ** 2).mean() / z.var())) if ok else 1.; o[f"{m}_{n}_abs_{b}"] = min(1., float(np.abs(v - z).mean() / np.abs(z - np.median(z)).mean())) if ok else 1.
    return o
def report():
    sys.path.append("audit"); import posterior as P; from multiprocessing import get_context; R = {r["seed"]: r for f in glob.glob("results/logn/*.jsonl") for r in map(json.loads, open(f)) if not f.endswith("graded.json")}; S = seeds(); assert set(R) == set(S), len(set(S) - set(R))
    E = []  # one family per process: the grader binds its generator at import
    for part in ([s for s in S if s in family_logn.BLOCK], [s for s in S if s not in family_logn.BLOCK]):
        with get_context("spawn").Pool(4) as Q: E += Q.map(grade, [R[s] for s in part], chunksize=2)
    json.dump(E, open("results/logn/graded.json", "w")); show = lambda d: (lambda v: f"{v[0]:+.3f} | {v[1]:+.3f} to {v[2]:+.3f} | {v[3]:+.3f} to {v[4]:+.3f}")(np.percentile(P.error(d), [50, 10, 90, 2.5, 97.5])); L = [e for e in E if e["side"] == "lognormal"]
    G = [("lognormal is true", L), ("- half A, the family's laws", [e for e in L if e["half"] == "A"]), ("- half B, multiplicative laws", [e for e in L if e["half"] == "B"])] + [(f"- s = {s}", [e for e in L if e["s"] == s]) for s in family_logn.NS] + [("normal is true, y > 0", [e for e in E if e["side"] == "normal"])]
    print(f"{len(E)} sets, failed {sum(r['status'] != 'ok' for r in R.values())}\n\n| sets | n | lognormal chosen | measure | now | normal only | harm of normal only | 80% | 95% |\n|---|---|---|---|---|---|---|---|---|")
    for t, Z in G:
        ms = [("right terms", "right", -1), ("squared error, target mean", "mean_sq_in", 1), ("squared error, target median", "median_sq_in", 1), ("absolute error, target mean", "mean_abs_in", 1), ("absolute error, target median", "median_abs_in", 1)] + ([("squared error, target mean, extrapolation", "mean_sq_ex", 1)] if t[0] != "-" else [])
        for n, k, g in ms: a, b = (np.array([float(e[f"{m}_{k}"]) for e in Z]) for m in ("now", "normal")); print(f"| {t} | {len(Z)} | {sum(e['chosen'] == 'lognormal' for e in Z)} | {n} | {a.mean():.3f} | {b.mean():.3f} | {show(g * (b - a))} |")
if __name__ == "__main__": one(int(sys.argv[2]), float(sys.argv[3])) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
