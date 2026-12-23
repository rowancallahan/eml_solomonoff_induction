"""New-law test: files for the hosts, grading, comparison.  Rules: notes/new_law_test_plan.md.  Committed before the draw.
usage, in the grid-linear checkout (numpy 2.5.5): export BLOCK OUT (X and y only, with hashes) | dry OUT (old fair_term data in the same format) | grade BLOCK ROWS.jsonl.. | read DRY ROWS.jsonl.. (dry run: every arm's equation is read and checked) | test (debug block's truths, no method)
A row: seed, method (ours pysr operon bms sissopp), status, secs (reference seconds, search + report, without start-up), host, shard, host_factor, host_factor_after, code, expr (inputs x1.., full precision; pysr and operon: the package's own default pick) mse_train (training error of the package's OWN prediction), and for pysr, operon: front (expr + complexity, loss | length, mse)"""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import re, json, hashlib, collections, multiprocessing, numpy as np, sympy as sp, mpmath as mp, new_laws as NL, leads as L
METHODS = ("ours", "pysr", "operon", "bms", "sissopp"); ARMS = ("ours", "pysr", "pysr_pick", "operon_default", "operon", "bms", "sissopp"); LIMIT = 125.; FLIPS = 100_000
sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest()
def write(out, D):  # D: seed -> X, y; no truth and no test target goes into this file
    np.savez_compressed(out, **{f"{s}_{k}": v for s, q in D.items() for k, v in zip("Xy", q)}); Z = np.load(out); assert len(Z.files) == 2 * len(D) and all(f[-2:] in ("_X", "_y") for f in Z.files)
    json.dump({str(s): sha(Z[f"{s}_X"], Z[f"{s}_y"]) for s in D}, open(out.removesuffix(".npz") + "_sha256.json", "w"), indent=0); print(len(D), "data sets", hashlib.sha256(open(out, "rb").read()).hexdigest())
def load(block): Z = np.load(block); return [dict(meta={k: v for k, v in m.items() if k not in ("truth", "sha256")}, truth=m["truth"], sha256=m["sha256"], **{k: Z[f"{m['seed']}_{k}"] for k in ("X", "y", "Xt", "ft", "Xe", "fe")}) for m in json.load(open(block + "_truths.json"))]
def expr(m, r, X, y):  # the arm's equation
    if m in ("ours", "bms", "sissopp", "pysr"): return r["expr"]
    if m == "pysr_pick": import pysr_pick as PP; return r["front"][PP.pick(X, y, r["front"])]["expr"]
    import operon_pick as OP; i = OP.pick(X, y, r["front"], sd=1. if m == "operon_default" else None)["mdl"]; return r["front"][i]["expr"]
def parse(x, m, xs):  # a decimal beyond the double range (|exponent| > 308) is read in floating point; as an exact fraction sympy never finishes
    big = {}
    def far(g): big[q := f"far{len(big)}"] = sp.Float(mp.mpf(g[1]) * mp.mpf(10) ** int(g[2])); return q
    x = re.sub(r"(?<![\w.])(\d+\.?\d*)[eE]([-+]?\d{3,})", lambda g: far(g) if abs(int(g[2])) > 308 else g[0], x.replace("^", "**")); return sp.sympify(x, locals={v.name: v for v in xs} | {v.name.upper(): v for v in xs} | dict(square=lambda a: a ** 2) | big)
REPAIR = {("bms", 850089): ("(x4 + 4.44321971029961)", "(x4 - 4.44321971029961)")}  # the printed sign of one constant is wrong; with the other sign the equation gives BMS's own training error to 15 digits
def repair(r):
    if (k := (r["method"], r["seed"])) not in REPAIR: return r
    a, b = REPAIR[k]; assert r["expr"].count(a) == 1; return r | dict(expr=r["expr"].replace(a, b))
def float32(r, X):  # Operon computes in Float32; large terms that cancel then shift its error
    return eval(r["expr"].replace("^", "**"), {"__builtins__": {}}, {q: getattr(np, q) for q in ("exp", "log", "sqrt", "sin", "cos", "square")} | {f"X{j + 1}": X[:, j].astype(np.float32) for j in range(X.shape[1])})
def reproduces(r, D):  # the printed equation gives the package's own training error; Float32 packages: 1%
    xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", positive=True); y = D["y"]
    with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(sp.lambdify(xs, parse(r["expr"], r["method"], xs), ["numpy", "scipy"])(*D["X"].T)), y.shape); ok = lambda v: bool(np.isrealobj(v) and abs(np.mean((v - y) ** 2) - r["mse_train"]) < .01 * r["mse_train"] + 1e-9 * y.var()); return ok(v) or r["method"] == "operon" and ok(float32(r, D["X"]))
def errors(e, xs, D):  # relative squared and absolute error against the noiseless law, capped at 1; not finite = 1
    g = sp.lambdify(xs, e, ["numpy", "scipy"]); o = {}
    for c, X, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(g(*X.T)), f.shape); ok = np.isrealobj(v) and np.isfinite(v).all(); a = np.median(f); o |= {f"mse_{c}": min(1., float(np.mean((v - f) ** 2) / f.var())) if ok else 1., f"mae_{c}": min(1., float(np.mean(np.abs(v - f)) / np.mean(np.abs(f - a)))) if ok else 1.}
    return o
def right(e, xs, D):  # the audit's grade and the limit guard
    import audit_cells as A; from limit_guard import bounded; f = np.broadcast_to(sp.lambdify(xs, NL.sym(D["truth"]), "numpy")(*D["X"].T), len(D["y"])); e = A.dust(e, xs, D["Xt"]); j = A.judge(e, xs, D["X"], D["y"], f, D["Xt"], D["ft"]); s = bool(j["match"] and not j["junk"] and j["near"])
    return dict(right=s and bounded(e, xs, D["Xt"], D["ft"]) < A.TOL, strict=s, skipped=bool(j.get("skipped")))
def one(a):
    m, r, D = a; xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", positive=True); out = dict(seed=r["seed"], arm=m, secs=r["secs"], status=r["status"], key=D["meta"]["key"]); fail = dict(right=False, strict=False, skipped=False, mse_in=1., mse_ex=1., mae_in=1., mae_ex=1.)
    if r["status"] != "ok" or r["secs"] > LIMIT: return out | fail | dict(failed=True)
    x = expr(m, r, D["X"], D["y"]); e = parse(x, m, xs); assert e.free_symbols <= set(xs), (m, r["seed"], x[:200])
    if e.has(sp.zoo, sp.nan, sp.I): return out | fail | dict(failed=True, expr=x)
    return out | errors(e, xs, D) | (right(e, xs, D) if e.free_symbols else dict(right=False, strict=False, skipped=False)) | dict(failed=False, expr=x)
def flips(d):  # two-sided sign-flip test on the mean paired difference
    d = np.asarray(d, float); d = d[d != 0]; rng = np.random.default_rng(0); t = abs(d.sum()); n = sum(int((np.abs((1 - 2. * rng.integers(0, 2, (1000, len(d)))) @ d) >= t - 1e-12).sum()) for _ in range(FLIPS // 1000)); return (n + 1) / (FLIPS + 1)
def compare(Q):
    V = collections.defaultdict(dict); [V[q["arm"]].__setitem__(q["seed"], q) for q in Q]; K = sorted(V["ours"]); assert all(sorted(v) == K for v in V.values()) and set(V) == set(ARMS); T = {}
    print(f"{len(K)} random laws with an added linear term, 5% noise, N = 300, 1-4 inputs\n\n| arm | right | mse_in | mse_ex | mae_in | mae_ex | failed |\n|---|---|---|---|---|---|---|")
    for m in ARMS: print(f"| {m} | {sum(q['right'] for q in V[m].values())} | " + " | ".join(f"{np.mean([q[c] for q in V[m].values()]):.4f}" for c in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {sum(q['failed'] for q in V[m].values())} |")
    print("\nours minus rival: mean [95% bootstrap interval], p; mse_in is the MAIN number\n\n| rival | measure | difference | p | verdict |\n|---|---|---|---|---|")
    for c in ("mse_in", "mse_ex", "right", "mae_in", "mae_ex"):
        for m in ARMS[1:]:
            d = np.array([float(V["ours"][k][c]) - float(V[m][k][c]) for k in K]); s = 1 if c == "right" else -1; p = L.signflip([int(v) for v in d]) if c == "right" else flips(d); _, lo, hi = L.boot({k: [v] for k, v in zip(K, d)}); T[c, m] = "level" if p >= .05 or not d.sum() else "ahead" if s * d.sum() > 0 else "behind"; print(f"| {m} | {c} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {p:.3g} | {T[c, m]} |")
    for c in ("mse_in", "mse_ex", "right", "mae_in", "mae_ex"):
        P = {n: {T[c, m] for m in ms} for n, ms in dict(PySR=("pysr", "pysr_pick"), Operon=("operon", "operon_default"), BMS=("bms",), SISSOpp=("sissopp",)).items()}; w = {n: "ahead" if v == {"ahead"} else "behind" if "behind" in v else "level" for n, v in P.items()}; print(f"{c}:", w, "| best" if set(w.values()) == {"ahead"} else "")
    print("laws no arm has right:", sum(not any(V[m][k]["right"] for m in ARMS) for k in K)); return T
def grade(block, files):
    B = {D["meta"]["seed"]: D for D in load(block)}; assert all(NL.digest(D) == D["sha256"] for D in B.values()); R = {}
    for r in (json.loads(l) for f in files for l in open(f)): assert (k := (r["method"], r["seed"])) not in R, k; R[k] = repair(r)
    assert set(R) == {(m, s) for m in METHODS for s in B}, "not complete: nothing is graded"; assert all(len({r["code"] for (m, _), r in R.items() if m == q}) == 1 for q in METHODS)
    bad = {(r["host"], r["shard"]) for r in R.values() if abs(r["host_factor_after"] / r["host_factor"] - 1) > .2}; assert not bad, ("rerun these shards for all methods", bad)
    off = [(m, s) for (m, s), r in R.items() if r["status"] == "ok" and not reproduces(r, B[s])]; assert not off, ("printed equation is not the package's own prediction: settle these before any grading", off)
    J = [(a, R[a.split("_")[0], s], B[s]) for a in ARMS for s in B]
    with multiprocessing.Pool(4) as P: Q = P.map(one, J, chunksize=4)
    open(f"{L.H}/results/new_law_grades.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in Q)); return compare(Q)
def read(block, files):  # the dry run: every row is read as in grade, against the real truths of the old fair_term laws
    import audit_cells as A; Z = np.load(block); C = [r for r in L.J("audit_rows") if r["suite"] == "fair_term" and r["method"] == "combined"][::15]; R = {(r["method"], r["seed"]): r for f in files for r in map(json.loads, open(f))}; assert set(R) == {(m, s) for m in METHODS for s in range(len(C))}, sorted({(m, s) for m in METHODS for s in range(len(C))} - set(R))
    for s, c in enumerate(C):
        X, y, Xc, fc = A.data("fair_term", c["case"], c["seed"]); assert np.array_equal(Z[f"{s}_X"], X) and np.array_equal(Z[f"{s}_y"], y); xs = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True); f = A.truth("fair_term", c["case"], c["seed"], X)
        for a in ARMS:
            r = R[a.split("_")[0], s]; D = dict(X=X, y=y)
            if r["status"] != "ok" or r["secs"] > LIMIT: print(s, c["case"], a, "FAILED", r["status"], r["secs"]); continue
            e = parse(x := expr(a, r, X, y), a, xs); v = np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*Xc.T)); j = A.judge(A.dust(e, xs, Xc), xs, X, y, f, Xc, fc); print(s, c["case"][:28], a, "reproduces", reproduces(r, D), "secs", r["secs"], "mse_in %.2g" % (np.mean((v - fc) ** 2) / fc.var()), "right", bool(j["match"] and not j["junk"] and j["near"]), x[:70], flush=True)
    print("host factors", {(r["host"], r["host_factor"], r["host_factor_after"]) for r in R.values()}, "codes", {(m, r["code"][:10]) for (m, _), r in R.items()})
def test():
    B = NL.build(NL.DEBUG[:16]); law = lambda D: D["truth"].rsplit(" + ", 1)[0]; J = lambda x, **k: [one(("ours", dict(seed=D["meta"]["seed"], status="ok", secs=10., expr=x(D)) | k, D)) for D in B]
    T, W, F, G = J(lambda D: str(NL.sym(D["truth"]))), J(lambda D: str(NL.sym(law(D)))), J(lambda D: "x1", secs=126.), J(lambda D: "x1", status="crash"); print("truth", sum(q["right"] for q in T), max(q["mse_in"] for q in T), "| law alone", sum(q["right"] for q in W), min(q["mse_in"] for q in W))
    assert all(q["right"] and q["mse_in"] < 1e-12 and q["mse_ex"] < 1e-12 for q in T) and not any(q["right"] for q in W) and min(q["mse_in"] for q in W) > .05 and all(q["failed"] and q["mse_in"] == q["mae_ex"] == 1 and not q["right"] for q in F + G)
    D = B[0]; m = float(np.var(D["y"])); r = dict(method="ours", expr=repr(float(D["y"].mean())), mse_train=m); assert reproduces(r, D) and not reproduces(r | dict(mse_train=1.02 * m), D)
    assert flips([1.] * 6) > .02 and flips([.1] * 30) < .001 and flips([.1, -.1] * 10) > .9; Z = [dict(q, arm=a) for a, v in zip(ARMS, (T, T, W, W, W, F, G)) for q in v]; C = compare(Z); assert C["mse_in", "pysr"] == "level" and C["mse_in", "pysr_pick"] == C["right", "operon"] == "ahead"; print("test ok")
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "test": test()
    if c == "export": write(a[1], {D["meta"]["seed"]: (D["X"], D["y"]) for D in load(a[0])})
    if c == "dry": import audit_cells as A; q = [r for r in L.J("audit_rows") if r["suite"] == "fair_term" and r["method"] == "combined"][::15]; write(a[0], {i: A.data("fair_term", r["case"], r["seed"])[:2] for i, r in enumerate(q)})
    if c == "read": read(a[0], a[1:])
    if c == "grade": grade(a[0], a[1:])
