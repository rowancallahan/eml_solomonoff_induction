"""Check 5. What the stored failures of Operon / gplearn / PySR become with the full 120 s and all operators (sin, cos). A random sample of rejected rows, not a new benchmark.
usage: cd grid-linear checkout; BUDGET=120 python audit_budget.py KIND N WT      KIND: operon_classic operon_wide gplearn_new_forms pysr_classic"""
import sys, os, json, time, random, types, resource, itertools; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]; sys.modules["bench"] = types.SimpleNamespace(TARGETS={})
assert os.environ["BUDGET"] == "120"
import numpy as np, sympy as sp, rand_base as RB, bl_grid as BL, bench_classic as BC, new_forms as NF, audit_common as A
np.seterr(all="ignore"); kind, n, W = sys.argv[1], int(sys.argv[2]), sys.argv[3]; pkg, s = kind.split("_", 1); P = lambda f: [json.loads(l) for l in open(f"{W}/{f}")]
if s == "classic": R = [((r["target"], r["noise"], r["seed"]), r["recovered"]) for r in P("bl-ref/results/fm_classic.jsonl" if pkg == "operon" else "bl-ref/results/bl_ref_classic.jsonl") if r["method"] == pkg]
elif s == "wide": R = [((r["case"], r["seed"]), r["exact"]) for i in range(4) for r in P(f"bl-grid/results/blgrid_{i}.jsonl") if r["method"] == pkg and r["suite"] == s]
else: R = [((r["case"], r["seed"]), r["exact"]) for r in P(f"grid-operon-gplearn/results/grid_gplearn_{s}.jsonl")]
def data(k):
    if s == "classic": return *BC.data(*k), 1e-6
    if s == "wide": D = BL.data(s, *k); return D[0], D[1], D[2], D[3], D[6]
    D = RB.like(s, [(f"{a}|{l}", q) for a, l, q in itertools.product(NF.NEW, BC.LVL, (0, 1, 2))].index(k)); return D["X"], D["y"], D["Xt"], D["ft"], 1e-6
def gplearn(X, y, seed):  # bench_classic.run_gplearn settings, generations added until 120 s are used
    from gplearn.genetic import SymbolicRegressor
    from gplearn.functions import make_function
    ex = make_function(function=lambda a: np.exp(np.clip(a, -50, 50)), name="exp", arity=1); t = time.time(); g = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos", "inv", ex), random_state=seed, warm_start=True, generations=20)
    while True:
        g.fit(X, y)
        if time.time() - t > 110: break
        g.set_params(generations=g.generations + 5)
    xs = RB.SYM(X.shape[1]); ops = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b if b != 0 else sp.Integer(1), sqrt=lambda a: sp.sqrt(sp.Abs(a)), log=lambda a: sp.log(sp.Abs(a)) if a != 0 else sp.Integer(0), sin=sp.sin, cos=sp.cos, inv=lambda a: 1 / a if a != 0 else sp.Integer(1), exp=sp.exp) | {f"X{j}": x for j, x in enumerate(xs)}
    return [sp.sympify(eval(str(g._program), {"__builtins__": {}}, ops))]
fail = sorted(k for k, ok in R if not ok); S = random.Random(kind).sample(fail, n)
for k in S:
    X, y, Xt, ft, tol = data(k); t = time.time(); e = (gplearn if pkg == "gplearn" else getattr(RB, pkg))(X, y, 0)[0]; secs = time.time() - t; D = dict(X=X, y=y, Xt=Xt, ft=ft); ok = bool(RB.score(e, D)[0]) if s != "wide" else BL.exact(e, Xt, ft, tol)
    print(json.dumps(dict(mode="budget", kind=kind, case=k, n_failed=len(fail), n_rows=len(R), exact=ok, secs=round(secs), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2), expr=str(e)[:120])), flush=True)
