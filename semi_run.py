"""a331ec8 on semi_real.py, as on the real sets: normal noise, and lognormal where y > 0, the higher evidence answers; 120 reference seconds, max_gb 8. usage: python semi_run.py FIRST N k/n (whole laws: FIRST and N are multiples of 4 from SEMI_BASE) -> results/semi/HOST.jsonl; python semi_run.py report FILES.. -> marks of notes/semi_real.md
env ONLY / SKIP: names of tables, for hosts that cannot load some; PERMUTE=1: the control with permuted columns, normal arm only; HOST, WT, FAMILY_DIR (family.py, family_grade.py, new_law_run.py of the auditor), SEMI_BASE, NPROC."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, collections, numpy as np; from multiprocessing.pool import ThreadPool
def one(s, B):
    np.seterr(all="ignore"); sys.path.append(os.environ["FAMILY_DIR"]); import semi_real as F, bench_unified as U, bench_suites as BS; D = F.draw(s); X, y = D["X"], D["y"]; t = time.time(); r = U.fit(X, y, "normal", budget=.92 * B)[1]; st = r["st"]
    print("ROW " + json.dumps(dict(seed=s, secs_raw=round(time.time() - t, 1), fit=r["noise"], expr=BS.equation(st, X.shape[1]), K=len(st.trees), lp=float(st.lp), logZ=r["logZ"]) | {k: D["meta"][k] for k in ("cell", "N", "p", "noise", "table", "donor", "arm", "law")}))
def go(a):
    s, F = a; p = subprocess.run(["bash", "-c", f'ulimit -v 9000000; exec timeout -k 10 {int(180 * F) + 400} "$@"', "_", sys.executable, "-W", "ignore", __file__, "one", str(s), str(120 * F)], capture_output=True, text=True)
    return dict(seed=s, host_factor=round(F, 3), status="ok" if p.returncode == 0 else f"exit {p.returncode}: {p.stderr[-300:]}") | (json.loads(p.stdout.split("ROW ")[1]) if p.returncode == 0 else {})
def same(text, D):  # an input that is an exact linear copy of a planted one (|r| = 1 on all rows) is written as that one: no data can tell them apart
    import sympy as sp, new_law_run as W, family_grade as G; p = D["meta"]["p"]; xs = G.syms(p); e = W.parse(text, "", xs); X = np.r_[D["X"], D["Xt"]]; true = sorted({j for t in D["meta"]["terms"] for j in t["inputs"]}); s = {}
    for q in e.free_symbols:
        j = xs.index(q)
        for i in true:
            if j not in true and abs(abs(np.corrcoef(X[:, i], X[:, j])[0, 1]) - 1) < 1e-10: b = float(np.polyfit(X[:, i], X[:, j], 1)[0]); s[q] = sp.Float(b, 15) * xs[i] + sp.Float(float(X[:, j].mean() - b * X[:, i].mean()), 15); break
    return str(e.subs(s)) if s else text
def grade(r):
    os.environ["FAMILY"] = "semi_real"; sys.path.append(os.environ["FAMILY_DIR"]); np.seterr(all="ignore"); import semi_real as F, family_grade as G, sympy as sp; D = F.draw(r["seed"]); m = D["meta"]; flat = [t for t in m["terms"] if F.value(t, D["Xt"][:600]).std() == 0]  # cannot be graded: notes/semi_real.md
    if flat and not (os.environ.get("KEEP") and m["law"] != 118): return None
    if r["status"] != "ok": return dict(seed=r["seed"], table=m["table"], law=m["law"], donor=m["donor"], arm=m["arm"], right=False, missed=sum(t["seen"] for t in m["terms"]), added=0, neighbour=0, mse=1., failed=True)
    r = r | dict(copied=(e := same(r["expr"], D)) != r["expr"], expr=e); g = G.grade(r["expr"], D); xs = G.syms(m["p"]); R = np.abs(np.corrcoef(D["X"].T)); true = sorted({j for t in m["terms"] for j in t["inputs"]}); import new_law_run as W; X = D["Xt"][:600]; near = 0
    for t in G.summands(W.parse(r["expr"], "", xs)):
        J = sorted(xs.index(q) for q in t.free_symbols)
        if J and G.match(t, xs, X, m["terms"]) is None: near += not set(J) <= set(true) and all(j in true or np.nanmax(R[j, true]) > .95 for j in J)
    return dict(seed=r["seed"], table=m["table"], law=m["law"], donor=m["donor"], arm=m["arm"], right=bool(g["right"]), missed=g["detectable"] - g["found"], added=g["false"], neighbour=int(near), mse=g["mse_in"], failed=False, detectable=g["detectable"], copied=r["copied"], fit=r["fit"], noise=m["noise"], cell=m["cell"])
def report(*files):
    sys.path.append("audit"); import posterior as P; from multiprocessing import Pool; R = [json.loads(l) for f in files for l in open(f)]
    with Pool(3) as Q: E = [e for e in Q.map(grade, R, chunksize=2) if e]
    json.dump(E, open(f"results/semi/graded{os.environ.get('KEEP', '')}.json", "w")); A = collections.defaultdict(dict); [A[e["arm"]].__setitem__(e["law"], e) for e in E]; arms = ("normal", "shape", "shape_ours", "shape_uneven"); L = sorted(set.intersection(*(set(A[a]) for a in arms))); T = sorted({A["normal"][l]["table"] for l in L}); K = ("right", "missed", "added", "neighbour", "mse", "failed")
    print(f"{len(E)} fits, {len(L)} complete laws on {len(T)} tables\n\n| arm | " + " | ".join(K) + " |\n|---|" + "---|" * len(K)); [print(f"| {a} | " + " | ".join(f"{np.mean([A[a][l][k] for l in L]):.3f}" for k in K) + " |") for a in arms]
    d = lambda a, b, k: np.array([np.mean([float(A[a][l][k]) - float(A[b][l][k]) for l in L if A[a][l]["table"] == t]) for t in T]); print("\n| loss (positive = worse than the base arm), unit = table | " + P.HEAD.replace("improvement", "median").replace("the amount", "the amount (.03 right, .01 error)") + " |\n|---|---|---|---|---|---|")
    for a, b in (("shape", "normal"), ("shape_ours", "normal"), ("shape_uneven", "shape")):
        for k, s, m in (("right", -1, .03), ("mse", 1, .01), ("missed", 1, .05), ("added", 1, .05)): z = P.error(s * d(a, b, k)); print(f"| {a} against {b}: {k} | {np.median(z):+.3f} | {np.percentile(z, 2.5):+.3f} to {np.percentile(z, 97.5):+.3f} | {np.percentile(z, 10):+.3f} to {np.percentile(z, 90):+.3f} | {(z > m).mean():.2f} | {('LOSS' if np.median(z) >= m and np.percentile(z, 10) > 0 else 'no loss shown') if k in ('right', 'mse') else 'no mark'} |")
    print("\nPer donor: mean loss (right terms, error) over its laws; described, no mark. Then without the donor whose removal moves the loss most\n| donor | laws | shape - normal: right | error | shape_uneven - shape: right | error |\n|---|---|---|---|---|---|"); dn = {l: A["normal"][l]["donor"] for l in L}; pairs = (("shape", "normal"), ("shape_uneven", "shape"))
    loss = lambda Q, a, b, k: float(np.mean([(float(A[a][l][k]) - float(A[b][l][k])) * (-1 if k == "right" else 1) for l in Q]))
    for q in sorted(set(dn.values())): Q = [l for l in L if dn[l] == q]; print(f"| {q} | {len(Q)} | " + " | ".join(f"{loss(Q, a, b, k):+.3f}" for a, b in pairs for k in ("right", "mse")) + " |")
    for a, b in (*pairs, ("shape_ours", "normal")):
        for k, sg in (("right", -1), ("mse", 1)):
            q = max(set(dn.values()), key=lambda q: abs(loss([l for l in L if dn[l] != q], a, b, k) - loss(L, a, b, k))); Q = [l for l in L if dn[l] != q]; d = [np.mean([float(A[a][l][k]) - float(A[b][l][k]) for l in Q if A[a][l]["table"] == t]) * sg for t in T if any(A[a][l]["table"] == t for l in Q)]; z = P.error(d); print(f"{a} against {b}, {k}: without {q} {np.median(z):+.3f}, 80% {np.percentile(z, 10):+.3f} to {np.percentile(z, 90):+.3f}")
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2]), float(sys.argv[3])); sys.exit()
    if sys.argv[1] == "report": report(*sys.argv[2:]); sys.exit()
    import real_cv as C; assert subprocess.run(["git", "diff", "--quiet", "a331ec8", "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    a, n = map(int, sys.argv[1:3]); base = int(os.environ["SEMI_BASE"]); sys.path.append(os.environ["FAMILY_DIR"]); import semi_real as F0; only, skip = (os.environ.get(q, "").split() for q in ("ONLY", "SKIP")); assert set(only + skip) <= set(F0.TABLES); take = lambda law: (t := F0.TABLES[law % len(F0.TABLES)]) not in skip and (not only or t in only); assert a % 4 == n % 4 == int(os.environ["SEMI_BASE"]) % 4; k = [int(v) for v in sys.argv[3].split("/")]; os.makedirs("results/semi", exist_ok=True); f = f"results/semi/{os.environ['HOST']}.jsonl"; done = {json.loads(l)["seed"] for l in open(f)} if os.path.exists(f) else set()
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(f, "a") as o:
        F = C.cal(P); print("host factor", round(F, 3), flush=True)
        for r in P.imap_unordered(go, [(s, F) for s in range(a, a + n) if (s - a) // 4 % k[1] == k[0] and s not in done and take((s - base) // 4) and (not F0.PERMUTE or (s - base) % 4 == 0)]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["seed"], r.get("arm"), r.get("table"), r.get("secs_raw"), r["status"][:200], flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
