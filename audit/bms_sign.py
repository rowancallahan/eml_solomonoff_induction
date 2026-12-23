"""BMS writes pow2(-(a)) as "-(a) ** 2", reads that as -(a^2), and fits and predicts with it; our adapters read (-a)^2.  A row with this fault does not fit the training data; with one sign flipped it does.
For every BMS row of the grid (120 s and 600 s): flip the sign of each summand, function argument, base and exponent, one at a time; report rows whose training mse falls below half.  usage, in the grid-linear checkout: bms_sign.py -> results/audit_bms_sign.jsonl"""
import sys, json, re, multiprocessing, numpy as np, sympy as sp, audit_cells as A
def nodes(e, p=()):
    for i, a in enumerate(e.args):
        if e.is_Add or e.is_Function or e.is_Pow and not (i == 1 and a.is_Integer): yield p + (i,)
        yield from nodes(a, p + (i,))
def flip(e, p): return -e if not p else e.func(*[flip(a, p[1:]) if i == p[0] else a for i, a in enumerate(e.args)])
def one(a):
    m, s, c, k, r, w = a; X, y = A.data(s, c, k)[:2]; p = X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", positive=bool(X.min() > 0) or None, real=True); cols = {}
    if s in A.SR and "model" in r: import srbench as B; cols = dict(zip(map(str, B.load(c, 0, 0)[6]), xs))
    x = r.get("expr") or ""; x = re.sub(r"\b[xX](\d+)\b", lambda g: f"x{int(g[1]) + 1}", x) if r.get("x0") == 0 else x
    if not x or r.get("status", "ok") != "ok": return None
    shift = not (r.get("fac_fixed") or (s, c.split("|")[0], k) in {("random", "rand_rand", q) for q in (23, 31, 128, 163)}); e = sp.sympify(x, locals={v.name: v for v in xs} | ({"gamma": lambda a: sp.gamma(a + 1)} if shift else {}) | cols)
    def mse(e):
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*X.T)), y.shape); return float(np.mean((v - y) ** 2)) if np.isrealobj(v) and np.isfinite(v).all() else np.inf
    m0 = mse(e); best = (m0, None)
    for q in nodes(e):
        f = flip(e, q); m1 = mse(f)
        if m1 < best[0]: best = (m1, f)
    return dict(method=m, suite=s, case=c, seed=k, src=w, mse=m0, var=float(y.var()), flipped=best[0], expr=str(best[1]) if best[0] < .5 * m0 else None)
if __name__ == "__main__":
    J = [q for q in A.rows() if q[0] in ("bms", "bms_600")]; print(len(J), "BMS rows")
    with multiprocessing.Pool(4) as P: Q = [q for q in P.imap_unordered(one, J, chunksize=4) if q]
    open(f"{A.ROOT}/results/audit_bms_sign.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in Q)); H = [q for q in Q if q["expr"]]; print(len(Q), "with an equation;", len(H), "improve by more than half when one sign is flipped")
    for q in H: print(q["method"], q["suite"], q["case"][:30], q["seed"], "mse/var %.3g -> %.3g" % (q["mse"] / q["var"], q["flipped"] / q["var"]))
