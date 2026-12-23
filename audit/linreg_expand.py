"""linreg, every method alike: multiply the equation out and compare its terms with the truth (exactly the true inputs, exactly the true product, its coefficient within .3 of 1.5 as in bench_linreg.score).  Lists rows where this differs from the stored grade.  usage, in the grid-linear checkout: linreg_expand.py"""
import json, sys, sympy as sp, numpy as np, collections, multiprocessing, bench_linreg as B
ROOT = "/home/user/eml_solomonoff_induction/results/"
def truth(case, seed): *_, beta, gamma = B.sim(seed=seed, Nt=2, **B.REGIMES[case]); return {(int(j) + 1,) for j in np.flatnonzero(beta)}, gamma and tuple(sorted((gamma[0] + 1, gamma[1] + 1)))
def one(r):
    S, g = truth(r["case"], r["seed"])
    if not r.get("expr") or r.get("status", "ok") != "ok": return None
    e = sp.sympify(r["expr"]); V = sorted(e.free_symbols, key=str)
    if not V: return r, False
    if not e.is_polynomial(*V): return r, False
    P = sp.Poly(sp.expand(e), *V); T = {tuple(sorted(int(str(v)[1:]) for v, a in zip(V, m) for _ in range(a))): float(c) for m, c in P.terms() if sum(m)}; big = max(map(abs, T.values())); T = {k: c for k, c in T.items() if abs(c) > 1e-6 * big}
    return r, {k for k in T if len(k) == 1} == S and {k for k in T if len(k) > 1} == ({g} if g else set()) and (not g or abs(T[g] - 1.5) < .3)
if __name__ == "__main__":
    import audit_cells as A; G = {(r["method"], r["case"], r["seed"]): r for r in map(json.loads, open(ROOT + "audit_rows.jsonl")) if r["suite"] == "linreg"}
    main = [G[m, c, k] | dict(expr=str(r.get("expr") or "")) for m, s, c, k, r, w in A.rows() if s == "linreg" and (m, c, k) in G]; import newgrid as NG; W = {(r["arm"], r["case"], r["seed"]): r for r in map(json.loads, open(ROOT + "audit_newgrid.jsonl")) if r["suite"] == "linreg"}
    new = [W[n, r["case"], r["seed"]] | dict(expr=str(r.get(f) or "")) for r in NG.load("final1", "6aac3e1") if r["suite"] == "linreg" for n, f in (("ours", "eq"), ("side_ic", "eq_ic"))]; main = [r for r in main if not (r["method"].endswith("_pick") or r["method"].startswith("operon"))]  # picks from a front are graded by refitting already, whatever way they are written
    for f, R in (("main grid", main), ("new grid", new)):
        with multiprocessing.Pool(4) as P: Q = [q for q in P.imap_unordered(one, R, chunksize=8) if q]
        n = lambda r: r["method"] + ("/" + r["arm"] if "arm" in r else ""); print(f, len(R), "rows,", len(Q), "with an equation"); print({m: (sum(bool(r["right"]) for r, _ in Q if n(r) == m), sum(o for r, o in Q if n(r) == m)) for m in sorted({n(r) for r, _ in Q})}, "(stored, multiplied out)")
        for r, o in Q:
            if o != bool(r["right"]): print("  ", n(r), r["case"], r["seed"], "stored", r["right"], "multiplied out", o, "|", r["expr"][:150])
