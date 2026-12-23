"""Why a331ec8 misses laws with sin / cos (new-law test, seeds 850,000-850,359, now development data).
usage: BLOCK=dir with block.npz, block_truths.json, new_law_grades.jsonl;  python periodic_diag.py check | one SEED F
one: a331ec8's own fit, as in the test (budget .92 x 120 x F raw s), then the truth as a state of the same model, constants refitted from the true ones."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, ast, time, numpy as np, sympy as sp; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as M, infer as I, bench_unified as U
from fractions import Fraction
D = os.environ["BLOCK"]; Z = np.load(f"{D}/block.npz"); T = {m["seed"]: m for m in json.load(open(f"{D}/block_truths.json"))}; Gr = {g["seed"]: g for g in map(json.loads, open(f"{D}/new_law_grades.jsonl")) if g["arm"] == "ours"}
data = lambda s: (Z[f"{s}_X"], Z[f"{s}_y"]); per = lambda s: "sin(" in T[s]["truth"] or "cos(" in T[s]["truth"]
FN = dict(exp="exp", log="ln", sqrt="sqrt", square="sq", sin="sin", cos="cos")
one1 = lambda e: e if isinstance(e, float) or e[0] != "sc" or e[2] != 1 else e[1]  # 1 * e
def tree(e):  # python expression -> float, or frozen tree (constants as floats: free)
    if isinstance(e, ast.Constant): return float(e.value)
    if isinstance(e, ast.Name): return ("x", int(e.id[1:]) - 1)
    if isinstance(e, ast.UnaryOp): a = tree(e.operand); assert isinstance(e.op, ast.USub); return -a if isinstance(a, float) else ("neg", a)
    if isinstance(e, ast.Call): a = tree(e.args[0]); return float(M.U[FN[e.func.id]](a)) if isinstance(a, float) else (FN[e.func.id], a)
    a, b = tree(e.left), tree(e.right); a, b = one1(a), one1(b); o = type(e.op).__name__; fa, fb = isinstance(a, float), isinstance(b, float)
    if o == "Pow":
        assert fb, "power"
        if fa: return a ** b
        n = abs(b); t = {1.: a, 2.: ("sq", a), 3.: ("cube", a), .5: ("sqrt", a), 4.: ("sq", ("sq", a)), 1.5: ("mul", a, ("sqrt", a))}.get(n) or ("exp", ("sc", ("ln", a), n)); return t if b > 0 else ("inv", t)
    if fa and fb: return dict(Add=a + b, Sub=a - b, Mult=a * b, Div=a / b)[o]
    if fb: return ("sh", a, b if o == "Add" else -b) if o in ("Add", "Sub") else ("sc", a, b if o == "Mult" else 1 / b)
    if fa: return ("sh", b, a) if o == "Add" else ("sh", ("neg", b), a) if o == "Sub" else ("sc", b, a) if o == "Mult" else ("sc", ("inv", b), a)
    return (dict(Add="add", Sub="sub", Mult="mul", Div="div")[o], a, b)
def pull(e):  # c * e' -> e': a constant factor inside a product or quotient is the root's own coefficient (left in, the fit is rank-deficient)
    if e[0] in ("sc", "neg"): return pull(e[1])
    if e[0] in ("mul", "div"): return (e[0], pull(e[1]), pull(e[2]))
    return (e[0], pull(e[1])) if e[0] == "inv" else e
def roots(e):  # additive terms without constant factors and offsets
    if e[0] in ("add", "sub"): return roots(e[1]) + roots(e[2])
    e = pull(e); return roots(e[1]) if e[0] == "sh" else roots(e) if e[0] in ("add", "sub") else [e]
def forms(s):  # the law as printed, expanded, and with every quotient taken apart: several equations of the grammar, one function
    X = sp.symbols("x1:5", positive=True); q = sp.sympify(T[s]["truth"], locals={x.name: x for x in X} | dict(square=lambda a: a ** 2)); S = [T[s]["truth"], str(sp.expand(q)), str(sp.expand(q, deep=False)), str(sp.factor(q)) , str(sp.cancel(q)) if not q.atoms(sp.Function) else str(q)]
    out = []
    for f in dict.fromkeys(S):
        R = list(dict.fromkeys(roots(tree(ast.parse(f, mode="eval").body)))); R not in out and out.append(R)
    return out
def check():
    for s in T:
        X, y = data(s); sd = T[s]["sd"] ; a = []
        for R in forms(s): A = np.c_[np.ones(len(y)), np.array([M.ev(e, X, None) for e in R]).T]; r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]; a.append(r.std() / sd)
        assert max(a) < 1.2 and min(a) > .8, (s, T[s]["truth"], a, forms(s))
    print(len(T), "laws: every form fits to the noise level; forms per law", np.bincount([len(forms(s)) for s in T]))
def truth(m, s):  # the truth in the model m: best form with refitted constants, then rational constants (Model.polish) -> state, and what peel's clean makes of it
    P = I.Peel(m, range(m.p)); S = [P.exact(0, [e for e in R]) for R in forms(s)]; S = [x for x in S if np.isfinite(x.lp)]
    if not S: return None, None
    a = max((m.polish(x) for x in S), key=lambda x: x.lp); return a, max((m.polish(P.clean(x)) for x in S), key=lambda x: x.lp)
def one(s, F):
    X, y = data(s); ms, f1 = {}, I.fast
    def fast(X, y, noise, **kw):
        t = time.time(); ev0 = []; m, tr = f1(X, y, noise, **kw); m.secs_search = time.time() - t; m.modal = [x.lp for x in (max(set(t_[-10:]), key=t_[-10:].count) for t_ in tr)]; ms[noise] = m; return m, tr
    U.G.fast = I.fast = fast; t = time.time(); d = U.fit(X, y, "normal", budget=.92 * 120 * F, seed=s, max_gb=8)[1]; secs = time.time() - t; st = d["st0"]; sd = T[s]["sd"]; out = dict(seed=s, truth=T[s]["truth"], secs=secs / F, answer=U.key(st), lp=st.lp, noise=d["noise"], mse_test=Gr[s]["mse_in"], right_test=Gr[s]["right"], runs={})
    for n, m in ms.items():
        late = time.time() > m.t_end; m.t_end = m.budget = np.inf; b = max(m.finite(), key=lambda x: x.lp); mu = U.pred(b, X); f = lambda x: None if x is None else dict(lp=x.lp, lev=x.lev, lpr=x.lpr, key=U.key(x), v=x.v.tolist(), finite=bool(m.finite([x])))
        if "DUMP" in os.environ: import pickle; pickle.dump([(x.top, x.trees, x.lev, x.lpr, x.v) for x in m.cache.values()], open(f"{os.environ['DUMP']}/{s}.{n}.pkl", "wb"))  # before the truth goes in
        a, c = truth(m, s)
        out["runs"][n] = dict(secs=m.secs_search / F, late=late, gate_open=bool(m.expanded), trace=m.trace, sweeps=[m.sweeps_shallow, m.sweeps], n=len(m.cache), modal=m.modal, best=f(b), resid=float((y - mu).std() / sd), truth=f(a), cleaned=f(c))
    print(json.dumps(out, default=lambda o: o.item()), flush=True)
def score(s):  # the truth alone, on a fresh model
    X, y = data(s); m = I.Model(X, y, "normal"); m.Pf = X; a, c = truth(m, s); f = lambda x: x and dict(lp=x.lp, lev=x.lev, lpr=x.lpr, key=U.key(x), v=x.v.tolist(), finite=bool(m.finite([x])))
    print(json.dumps(dict(seed=s, truth=f(a), cleaned=f(c)), default=lambda o: o.item()), flush=True)
if __name__ == "__main__": check() if sys.argv[1] == "check" else score(int(sys.argv[2])) if sys.argv[1] == "score" else one(int(sys.argv[2]), float(sys.argv[3]))
