"""python recheck_print.py PRIOR_TEST.jsonl STATES_DIR : did declaring the inputs positive (old decide.text) change any printed equation?  GA as before.
The same state printed both ways, both evaluated on 2,000 test inputs and compared with the model's own predictions: every reported state of the prior test (constants refitted; the rows hold only the trees) and the 30 best saved states of every set of decide.py."""
import os, sys, json, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"
from fractions import Fraction; import numpy as np, sympy as sp, decide as DE, loss as L; from multiprocessing import Pool
def both(st, D, p):  # largest relative difference to the model's predictions: old printer, new printer
    X = D["Xt"]; mu = DE.U.pred(st, X); k = np.isfinite(mu); out = []
    for pos in (dict(positive=True), dict(real=True)):
        xs = sp.symbols(f"x1:{p + 1}", **pos); f = lambda v: sp.Float(float(v), 17); it = st.items(); e = f(st.v[0]) + sum(f(b) * DE.MD.sym(t, xs, iter(th)) for b, (t, th) in zip(st.v[1:], it)); e = sp.exp(e) if st.top else e
        J = [j for j, x in enumerate(xs) if x in e.free_symbols]
        with np.errstate(all="ignore"): q = np.broadcast_to(sp.lambdify([xs[j] for j in J], e, "numpy")(*X[:, J].T), len(X)); out.append(float(np.max(np.where(np.isfinite(q[k]), np.abs(q[k] - mu[k]), np.inf) / (np.abs(mu[k]) + mu[k].std() + 1e-300))))
    return out
def prior(r): D = L.F.draw(r["seed"]); return [(r["seed"], r["arm"], r["key"][:90], *both(L.infer.Model(D["X"], D["y"], r["noise_model"]).score(r["top"], eval(r["trees"], dict(Fraction=Fraction))), D, D["meta"]["p"]))]
def saved(a): s, d = a; z = pickle.load(open(f"{d}/{s}.pkl", "rb")); D = L.F.draw(s); return [(s, i, "", *both(L.model.State(*c), D, D["meta"]["p"])) for i, c in enumerate(z["states"][:30])]
if __name__ == "__main__":
    with Pool(4) as P: A = sum(P.map(prior, [r for r in map(json.loads, open(sys.argv[1])) if r["group"] == "family"], chunksize=4), []); B = sum(P.map(saved, [(s, sys.argv[2]) for s in range(810_000, 810_100)], chunksize=2), [])
    for n, Q in (("prior test, reported equations", A), ("decide.py, 30 best states per set", B)): print(f"{n}: {len(Q)} | old printer differs from the model by > 1e-6 in {sum(q[3] > 1e-6 for q in Q)}, new in {sum(q[4] > 1e-6 for q in Q)} | largest {max(q[3] for q in Q):.1e}, {max(q[4] for q in Q):.1e}"); [print("  ", q) for q in Q[:] if max(q[3:]) > 1e-6][:12]
