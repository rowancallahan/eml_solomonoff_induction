"""graph-v2 MAP rows (results/v2_{classic,wide}.jsonl: sympy `equation` + Laplace `refit` est/se) -> extract_lean.py JSON in results/graph_models_v2/.
usage: python v2_to_lean.py V2_CLASSIC.jsonl V2_WIDE.jsonl.   Floats are snapped to the simplest rational inside the 95% Laplace interval of the estimate they came from."""
import sys, json, os, numpy as np, sympy as sp
from types import SimpleNamespace as NS
import bench_unified as U, extract_lean as EL, bench_classic as BC, bench_wide as BW

def convert(r, name):
    X, y, Xg, fg = BC.data(r["target"], r["lvl"], r["seed"]) if r["suite"] == "classic" else BW.data(r["target"], r["nz"], r["seed"])
    p = X.shape[1]; xs = {f"x{k + 1}": sp.Symbol(f"x{k}", positive=bool(X[:, k].min() > 0), real=True) for k in range(p)}; est, se = r["refit"]["est"], r["refit"]["se"]
    eq = sp.sympify(r["equation"], locals=xs)
    def snap(f):  # Float -> rational; the float is an estimate (est_i), or the prefactor exp(est_i) of a log-link model
        v = float(f); d = [abs(e - v) - 1e-4 * abs(v) for e in est]; l = [abs(np.exp(e) - v) - 1e-4 * v for e in est]; i, j = int(np.argmin(d)), int(np.argmin(l))
        if d[i] <= 0: return sp.Rational(U.rat(v, se[i])[0])
        return sp.exp(sp.Rational(U.rat(np.log(v), se[j])[0])) if v > 0 and l[j] <= 0 else sp.Rational(U.rat(v, 1e-3 * abs(v))[0])
    eq = eq.xreplace({f: snap(f) for f in eq.atoms(sp.Float)}); js = U.to_lean_json(NS(p=p, nc=0, base=X.T), "gaussian", [sp.Integer(0), sp.Integer(1)], [eq])
    if js is None: return None, None
    js["name"] = name; js["assume"] = [str(c) for c in EL.build(js)["conds"]]; Xb = np.r_[X, Xg]
    js["assume_holds_on_box"] = bool(all((sp.lambdify(sp.symbols(f"x0:{p}"), sp.sympify(c), "numpy")(*Xb.T) > 0).all() for c in js["assume"])); return js, eq

if __name__ == "__main__":
    os.makedirs("results/graph_models_v2", exist_ok=True); n = k = 0
    for f in sys.argv[1:]:
        for r in map(json.loads, open(f)):
            if not r["recovered"]: continue
            n += 1; name = f"v2_{n:03d}_" + "".join(c if c.isalnum() else "_" for c in r["suite"] + "_" + r["target"])[:50] + f"_{r.get('lvl', r.get('nz'))}_{r['noise']}_{r['seed']}".replace('.', 'p')
            js, eq = convert(r, name)
            if js is None: print("NOT EXPRESSIBLE", name, r["equation"]); continue
            json.dump(js, open(f"results/graph_models_v2/{name}.json", "w"), indent=1); k += 1
    print(k, "exported of", n, "recovered")
