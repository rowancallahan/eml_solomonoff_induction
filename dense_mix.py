"""One model, one evidence, after the search: y = graph + a + e, cov(e) = s2 (I + h K), K = Zs Zs' (inputs standardised). States = (graph, h): graphs saved by a331ec8 (the TOP best; where only the reported one was stored, that one) and the empty graph.
h in {0} and the 6 values of class Linear, prior 1/7 each, times the graph's own prior. h = 0 is a331ec8's score, the empty graph with h > 0 its dense state. The prediction is the average over the states. Constants inside roots stay at the stored fit; exp output and lognormal noise are linearised at it.
usage: python dense_mix.py family STATES.jsonl.gz | block | real  -> results/dense_mix_*.json (FAMILY_DIR)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, ast, json, gzip, glob, collections, numpy as np, model as M; sys.path.append("audit"); from fractions import Fraction; from math import lgamma, log; from scipy.special import logsumexp; from multiprocessing import get_context
TOP = 10; NAMES = {k: getattr(np, k) for k in ("exp", "log", "sqrt", "sin", "cos")}
def mix(X, y, Z, G):  # G: (noise, top, F(X), F(Z), (a, b), number of collapsed reals, log prior) -> log weights [graph, h], predictions [graph, h, row]
    N = len(y); mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 0, sd, 1.); A, T = (X - mu) / sd, (Z - mu) / sd; d, Q = np.linalg.eigh(A @ A.T); d = np.maximum(d, 0); KT = (T @ A.T) @ Q
    lam = np.r_[0, np.minimum(np.array([.1, .3, 1, 3, 10, 30]) * (N - 1) / d.sum(), 1.)]; L, P = np.empty((len(G), 7)), np.empty((len(G), 7, len(Z)))
    for g, (noise, top, F, FZ, v, n, lpr) in enumerate(G):
        ln = noise == "lognormal"; assert ln or noise == "normal"; z = np.log(y) if ln else y; D, DZ = np.c_[np.ones(N), F], np.c_[np.ones(len(Z)), FZ]; eta = D @ v
        if ln == bool(top): J, t = D, z
        else: m = np.exp(eta) if top else eta; J = D * (m if top else 1 / m)[:, None]; t = z - (m if top else np.log(m)) + J @ v
        q, qJ, qt = Q.T @ (z - z.mean()), Q.T @ J, Q.T @ t
        for i, h in enumerate(lam):
            w = 1 / (1 + h * d); c = np.linalg.norm(J, axis=0); b = np.linalg.lstsq(np.sqrt(w)[:, None] * qJ / c, np.sqrt(w) * qt, rcond=None)[0] / c; r = qt - qJ @ b; zz = w @ (q * q); e, u = DZ @ b, h * KT @ (w * r)
            L[g, i] = lgamma((N - 1) / 2) - (N - 1) / 2 * log(np.pi * zz) - log(N) / 2 - ln * z.sum() + np.log(w).sum() / 2 + (N - 1 - n) / 2 * log(1 + N) - (N - 1) / 2 * np.log1p(N * (w @ (r * r)) / zz) + lpr - log(7)
            P[g, i] = (np.exp(e + u) if top else e * np.exp(u)) if ln else (np.exp(e) if top else e) + u
    return L, P
def tree(s):  # inverse of model.show (constants free: c)
    def f():
        nonlocal s
        if m := re.match(r"x(\d+)", s): s = s[m.end():]; return "x", int(m[1]) - 1
        if m := re.match(r"(\()?(c|-?\d+(?:/\d+)?)( \+ |\*)", s):
            s = s[m.end():]; e = f(); assert bool(m[1]) == (m[3] != "*")
            if m[1]: assert s[0] == ")"; s = s[1:]
            return ("sh" if m[1] else "sc", e) + (() if m[2] == "c" else (Fraction(m[2]),))
        if s[0] == "1": s = s[1:]; return "1",
        m = re.match(r"(\w+)\(", s); s = s[m.end():]; a = [f()]
        while s[0] == ",": s = s[2:]; a.append(f())
        assert s[0] == ")"; s = s[1:]; return m[1], *a
    e = [f()]
    while s: assert s[:3] == " + ", s; s = s[3:]; e.append(f())
    return e
def graph(noise, top, trees, v, X, Z, lpr=None): v = np.array(v, float); K = len(trees); D = lambda A: M.Model.design(None, trees, v[1 + K:], A)[:, 1:]; return noise, top, D(X), D(Z), v[:1 + K], len(v) - 1, M.Model(X, np.ones(len(X))).lprior(top, tuple(trees)) if lpr is None else lpr
def empty(X, y, Z, noise="normal"): return noise, 0, np.empty((len(X), 0)), np.empty((len(Z), 0)), np.array([y.mean()]), 0, -M.LN2 * (1 + np.log2(1.25))
def text(r, X, y, Z):  # the reported equation of a dense_block row: columns = its terms; the number of reals follows from its stored score
    e = ast.parse(r["expr"], mode="eval").body; top = r["expr"].startswith("exp(") and e.func.id == "exp" if isinstance(e, ast.Call) else False; e = e.args[0] if top else e; T = []
    def walk(e, s=1.):
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Sub)): walk(e.left, s); walk(e.right, s if isinstance(e.op, ast.Add) else -s)
        else: T.append((s, compile(ast.Expression(e), "", "eval")))
    walk(e); at = lambda c, A: np.asarray(eval(c, {"__builtins__": {}}, NAMES | {f"x{j + 1}": A[:, j] for j in range(A.shape[1])}), float); C = [(s, c) for s, c in T if at(c, X).ndim]; a = sum(s * float(at(c, X)) for s, c in T if not at(c, X).ndim)
    F, FZ = [np.array([s * at(c, A) for s, c in C]).reshape(-1, len(A)).T for A in (X, Z)]; v = np.r_[a, np.ones(len(C))]; g = ("normal", int(top), F, FZ, v, 0, r["lpr"]); L = mix(X, y, X[:1], [(*g[:3], F[:1], *g[4:])])[0][0, 0] + log(7); n = (L - r["lp"]) / (np.log1p(len(y)) / 2); return (*g[:5], round(n), r["lpr"]), abs(n - round(n))
def out(L, P, err):  # errors of the averages and where the weight is. Last graph = empty, graph 0 = the best
    a = lambda S: err(np.tensordot(np.exp(L[S] - logsumexp(L[S])), P[S], 1)); W = np.exp(L - logsumexp(L)); H = np.zeros(L.shape, bool); H[:, 0] = True; I = H.copy(); I[-1] = True; one = np.zeros(L.shape, bool); one[[0, -1]] = True
    return dict(graphs=a(H), graphs_or_dense=a(I), joint=a(H | True), joint_one=a(one), w_h0=float(W[:-1, 0].sum()), w_both=float(W[:-1, 1:].sum()), w_dense=float(W[-1, 1:].sum()), w_const=float(W[-1, 0]))
def syn(a):
    r, fam = a; sys.path.insert(0, os.environ["FAMILY_DIR"]); np.seterr(all="ignore"); D = __import__(fam).draw(r["seed"]); X, y, Z, f = D["X"], D["y"], D["Xt"], D["ft"]; err = lambda p: min(1., float(np.mean((p - f) ** 2) / f.var())) if np.isfinite(p).all() else 1.
    if fam == "family": G = [graph(r["noise"], t, list(eval(e, {"Fraction": Fraction})), v, X, Z, l) for (t, e, v), l in [q for q in zip(r["states"], r["lpr"]) if q[0][1] != "()"][:TOP]]; off = 0.
    else: g, off = text(r, X, y, Z); G = [g] if g[2].shape[1] else []
    L, P = mix(X, y, Z, G + [empty(X, y, Z)]); s = [l for (t, e, v), l in zip(r["states"], r["lp"]) if e != "()"][:TOP] if fam == "family" else []; return r["seed"], D["meta"]["cell"], out(L, P, err) | dict(off=float(max([off, *np.abs(L[:len(s), 0] + log(7) - s)])))
def real(a):
    n, new, R = a; np.seterr(all="ignore"); C = __import__("real_new" if new else "real_cv"); T = collections.Counter()
    for r in R:
        X, y, Z, z = C.split(n, r["split"]); o = r["out"]["ours"]; k = o["key"]; top = k.startswith("exp: "); E = tree(k[5 * top:]) if len(o["v"]) > 1 else []; G = [graph(o["noise"], int(top), E, o["v"], X, Z)] if E else []; b = float(((z - y.mean()) ** 2).sum())
        L, P = mix(X, y, Z, G + [empty(X, y, Z)]); q = out(L, P, lambda p: float(((p - z) ** 2).sum()) if np.isfinite(p).all() else b); q |= {i: v * b for i, v in q.items() if i[:2] == "w_"}; T.update(q | dict(base=b, lognormal=b * (o["noise"] == "lognormal"), off=b * abs(L[0, 0] + log(7) - o["lp"]) * bool(E)))
    return n, next(("wide, " if t["wide"] else "") + t["tag"] for t in json.load(open("results/real_tags.json")) if t["set"] == n), {k: v / T["base"] if k[:2] == "w_" or k in ("off", "lognormal") else min(1., v / T["base"]) for k, v in T.items() if k != "base"}
def main(w):
    import posterior as Po; F = real if w == "real" else syn
    if w == "family": J = [(json.loads(l), "family") for l in gzip.open(sys.argv[2], "rt")]
    if w == "block": J = [(json.loads(l), "family_dense") for f in sorted(glob.glob("results/dense_block/*.jsonl")) for l in open(f)]
    if w == "real":
        J = []
        for m, new in (("real_cv_report", False), ("real_new_report", True)):
            G = collections.defaultdict(list); [G[r["dataset"]].append(r) for r in __import__(m).rows() if r["method"] == "ours" and r["split"][0] == "f" and r["status"] == "ok"]; J += [(n, new, R) for n, R in G.items() if len(R) == 5]
    with get_context("spawn").Pool(3, maxtasksperchild=1 if w == "real" else None) as Q: E = Q.map(F, J, chunksize=1)
    old = {r[0]: r[2] for r in json.load(open(f"results/dense_both_{w}.json"))}; E = [(s, c, {k: old[s][k] for k in ("equation", "dense", "more", "both")} | q) for s, c, q in E]; json.dump(E, open(f"results/dense_mix_{w}.json", "w")); K = list(E[0][2])
    print(f"## {w}\n| part | sets | " + " | ".join(K) + " |\n|---|---|" + "---|" * len(K)); [print(f"| {g or 'all'} | {len(R)} | " + " | ".join(f"{np.mean([r[2][k] for r in R]):.3f}" for k in K) + " |") for g in [None, *sorted({r[1] for r in E})] for R in [[r for r in E if g in (None, r[1])]]]
    print("\n| gain of joint over | median | 95% interval | 80% interval | P(more than the amount) | verdict |\n|---|---|---|---|---|---|"); [print(f"| {k} | " + Po.show(Po.error([r[2][k] - r[2]["joint"] for r in E]), "error", .8) + " |") for k in ("equation", "more", "both", "graphs_or_dense")]
    print("\nlargest |stored score - score at h = 0|:", sorted(((round(r[2]["off"], 3), r[0]) for r in E), reverse=True)[:8])
if __name__ == "__main__": main(sys.argv[1])
