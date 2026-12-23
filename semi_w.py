"""Price against fit, and the prior share w of plain inputs (now W0 = .115), as comparisons of TWO stored graphs on the normal arm of semi_real.py; no search, no new recovery rate.
The rows hold the equation, not the graph: the graph is rebuilt from the equation and accepted only if it gives the stored score to .02 nats on its own data. w = 1/2 (branch mild-symbolic, prior_w.patch): + ln(.5 / W0) per plain root, + ln(.5 / (1 - W0)) per other root.
Laws not right: best right graph (semi_cause.py) against the answer. Laws right: the answer against the answers the same law got in the other three noise arms, scored on the normal arm's data. usage: env as semi_run.py; python semi_w.py FILES.. -> results/semi/w.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["FAMILY"] = "semi_real"
import sys, json, itertools, collections, numpy as np, sympy as sp; from fractions import Fraction; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ["FAMILY_DIR"]]
import model as M; from semi_cause import TREE
W0 = 2. ** -(M.LZ + 1); A, B = np.log(.5 / W0), np.log(.5 / (1 - W0)); shift = lambda E: sum(A if e[0] == "x" else B for e in E)
def scale(c, L):  # c * tree: a free constant, or a rational one
    f = Fraction(float(c)).limit_denominator(12); return [(("sc", e), [float(c)] + th) for e, th in L] + ([(("sc", e, f), th) for e, th in L] if abs(float(f) - float(c)) < 1e-6 * abs(float(c)) else [])
def two(op, P, Q): return [((op, a, b), s + t) for (a, s), (b, t) in itertools.product(P, Q)]
def trees(e, xs):  # sympy expression -> candidate (tree, constants)
    if e.is_Symbol: return [(("x", xs.index(e)), [])]
    if e.is_Number: return []
    F = {sp.log: "ln", sp.sin: "sin", sp.cos: "cos", sp.exp: "exp"}
    if e.func in F: return [((F[e.func], a), t) for a, t in trees(e.args[0], xs)]
    if e.is_Pow:
        b, k = trees(e.base, xs), float(e.exp); U = {2.: ["sq"], 3.: ["cube"], .5: ["sqrt"], -1.: ["inv"], -2.: ["sq", "inv"], -.5: ["sqrt", "inv"], 4.: ["sq", "sq"], -3.: ["cube", "inv"], 1.5: ["cube", "sqrt"], 6.: ["cube", "sq"]}.get(k)
        if U is None: return []
        for u in U: b = [((u, a), t) for a, t in b]
        return b + ([(("mul", a, a), t) for a, t in trees(e.base, xs)] if k == 2 else [])
    if e.is_Mul:
        c, r = e.as_coeff_Mul()
        if c != 1: return scale(c, trees(r, xs)) + ([(("neg", a), t) for a, t in trees(r, xs)] if c == -1 else [])
        n = [a for a in e.args if not (a.is_Pow and a.exp.is_negative)]; d = [1 / a for a in e.args if a.is_Pow and a.exp.is_negative]
        def prod(Z): L = trees(Z[0], xs); [L := two("mul", L, trees(z, xs)) for z in Z[1:]]; return L
        return prod(n) if not d else [(("inv", a), t) for a, t in prod(d)] if not n else two("div", prod(n), prod(d))
    if e.is_Add:
        c, r = e.as_coeff_Add()
        if c != 0: return [(("sh", a), [float(c)] + t) for a, t in trees(r, xs)] + [(("sh", a, f), t) for a, t in trees(r, xs) if abs(float(f := Fraction(float(c)).limit_denominator(12)) - float(c)) < 1e-6 * abs(float(c))]
        Z = list(e.args); L = []
        for P in itertools.permutations(Z) if len(Z) <= 3 else [Z]:
            Q = trees(P[0], xs)
            for z in P[1:]: Q = two("add", Q, trees(z, xs)) + two("sub", Q, trees(-z, xs))
            L += Q
        return L[:400]
    return []
def rebuild(m, r):  # -> the roots whose score is the stored one, else None
    xs = sp.symbols(f"x1:{m.p + 1}", positive=True); e = sp.sympify(r["expr"], locals={v.name: v for v in xs}); T = [t for t in sp.Add.make_args(e) if t.free_symbols]
    if len(T) != r["K"] or r["fit"] != m.noise: return None
    C = [trees(t.as_coeff_Mul()[1], xs) for t in T]
    if not all(C): return None
    C = [list({repr(M.canon(a)): (M.canon(a), t) for a, t in c}.values()) for c in C]; lev = {}
    for q in itertools.islice(itertools.product(*C), 3000):
        q = sorted(q, key=lambda z: repr(z[0])); E = tuple(a for a, _ in q); th = np.array([v for _, t in q for v in t], float); k = len(th); p = m.lprior(0, E)
        if k not in lev: lev[k] = m.fit(0, E, th, tol=1e-12)[0]
        if abs(lev[k] + p - r["lp"]) < .02: return E, th, lev[k], p
    return None
def job(a):
    c, R = a; np.seterr(all="ignore"); import semi_real as F; D = F.draw(c["seed"]); m = M.Model(D["X"], D["y"], "normal"); T = D["meta"]["terms"]; o = rebuild(m, R[0]); q = dict(seed=c["seed"], right=c["right"], rebuilt=o is not None)
    if o is None: return q
    E, th, lev, pr = o; q |= dict(lev=lev, prior=pr, shift=shift(E))
    if not c["right"]: return q | dict(t_lev=c["lev"], t_prior=c["prior"], t_shift=shift([M.canon(TREE[T[i]["kind"]](*T[i]["inputs"])) for i in c["used"]]))
    q["other"] = []
    for r in R[1:]:
        if r["fit"] != "normal": continue
        d = F.draw(r["seed"]); z = rebuild(M.Model(d["X"], d["y"], "normal"), r)
        if z is not None and z[0] != E: l = m.fit(0, z[0], z[1], tol=1e-12)[0]; p = m.lprior(0, z[0]); q["other"].append([l - lev, p - pr, shift(z[0]) - q["shift"]])
        q["n_other"] = q.get("n_other", 0) + (z is not None)
    return q
if __name__ == "__main__":
    from multiprocessing import Pool; C = json.load(open("results/semi/cause.json")); R = {r["seed"]: r for f in sys.argv[1:] for r in map(json.loads, open(f))}
    with Pool(4) as P: E = P.map(job, [(c, [R[c["seed"] + k] for k in range(4)]) for c in C], chunksize=2)
    json.dump(E, open("results/semi/w.json", "w")); W = [e for e in E if not e["right"]]; Z = [e for e in W if e["rebuilt"]]; G = [e for e in E if e["right"] and e["rebuilt"]]; cz = {c["seed"]: c["diff"] for c in C}
    N = [e for e in Z if cz[e["seed"]] <= .5]; l = np.array([e["t_lev"] - e["lev"] for e in N]); p = np.array([e["t_prior"] - e["prior"] for e in N]); s = np.array([e["t_shift"] - e["shift"] for e in N])
    print(f"not right: {len(W)}, graph rebuilt {len(Z)}; of the {sum(cz[e['seed']] <= .5 for e in W)} that are not search: {len(N)}"); Q = lambda v: np.round(np.percentile(v, [10, 25, 50, 75, 90]), 1)
    print("right graph - answer, percentiles 10 25 50 75 90: fit", Q(l), "price", Q(p), "sum", Q(l + p)); print("fit against the right graph (< 0):", int((l < 0).sum()), "| price against it:", int((p < 0).sum()), "| both:", int(((l < 0) & (p < 0)).sum()), "| fit for it, price outweighs:", int(((l > 0) & (l + p < 0)).sum()), "| price for it, fit outweighs:", int(((p > 0) & (l + p < 0)).sum()))
    print("right graph wins (> 0): now", int((l + p > 1e-6).sum()), "| at w = 1/2", int((l + p + s > 1e-6).sum()), "| newly", int(((l + p <= 1e-6) & (l + p + s > 1e-6)).sum()), "| given up", int(((l + p > 1e-6) & (l + p + s <= 1e-6)).sum()))
    H = [e for e in G if e["other"]]; b = [max(a + c for a, c, _ in e["other"]) for e in H]; w = [max(a + c + d for a, c, d in e["other"]) for e in H]; print(f"right: {sum(e['right'] for e in E)}, rebuilt {len(G)}, with a different graph from another arm {len(H)}; the other graph wins now {sum(v > 1e-6 for v in b)}, at w = 1/2 {sum(v > 1e-6 for v in w)}")
