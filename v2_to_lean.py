"""graph-v2 MAP rows (results/v2_{classic,wide}.jsonl: sympy `equation` + Laplace `refit` est/se) -> extract_lean.py JSON in results/graph_models_v2/.
usage: python v2_to_lean.py V2_CLASSIC.jsonl V2_WIDE.jsonl.   Floats are snapped to the simplest rational inside the 95% Laplace interval of the estimate they came from."""
import sys, json, os, re, itertools, numpy as np, sympy as sp
from types import SimpleNamespace as NS
import bench_unified as U, extract_lean as EL, bench_classic as BC, bench_wide as BW, bench_autofe as BA, bench as B

def data(r):  # (X, Xg, fg): the suite's own simulator, seeded as the v2 run
    t, sd, su = r["target"], int(r["seed"]), r["suite"]
    if su == "classic": X, y, Xg, fg = BC.data(t, float(r["lvl"]), sd)
    elif su == "wide": X, y, Xg, fg = BW.data(t, r["nz"], sd)
    elif su == "autofe": X, y, Xg, fg, _, _, _ = BA.sim(t, 5, 1000, 10, sd)
    elif su == "single":
        f, _ = B.TARGETS[t]; xv = np.random.default_rng(sd).uniform(B.LO, B.HI, B.N); X, Xg = xv[:, None], np.linspace(B.LO, B.HI, 1000)[:, None]; fg = f(Xg[:, 0])
    else:  # ode: state samples X and the grid on the true and the new trajectory (as bench_unified.ode)
        from scipy.integrate import solve_ivp; from scipy.signal import savgol_filter as sg
        sn, rhs, z0, z1, T = U.ODES[r["system"]]; syms = sp.symbols(sn, real=True); F = sp.lambdify(syms, [sp.sympify(q, locals=dict(zip(sn, syms))) for q in rhs]); tt = np.linspace(0, T, 1000)
        sim = lambda z: solve_ivp(lambda _, z: F(*z), tt[[0, -1]], z, t_eval=tt, rtol=1e-9, atol=1e-9).y.T
        Z = sim(z0); Zn = Z + .01 * Z.std(0) * np.random.default_rng(0).standard_normal(Z.shape); X = sg(Zn, 31, 3, axis=0)[15:-15:10]; Xg = np.r_[Z, sim(z1)][::5]
        fg = np.array([F(*z) for z in Xg], float)[:, int(np.argmax([r["target"].split(": ")[1].startswith(f"d{v}/dt") for v in sn]))]
    return X, Xg, fg

def from_key(r, xs, Xg, fg):  # v2 headline rows have no `equation`: rebuild mean = [exp] (a + sum b_k root_k) from the key and refit est = [a, b_1..b_K, constants in text order]; roots may be permuted, so check on the noiseless grid
    est = r["refit"]["est"]; top = r["key"].startswith("exp: "); txt = r["key"][5:] if top else r["key"]; roots, d, cur = [], 0, ""
    for i, ch in enumerate(txt):
        d += ch == "("; d -= ch == ")"
        if d == 0 and txt[i:i + 3] == " + ": roots.append(cur); cur = ""
        else: cur += ch
    roots.append(cur); roots = [q.strip(" +") for q in roots]; K = len(roots)
    for perm in itertools.permutations(range(K)):
        it = iter(est[1 + K:])
        def P(t):  # recursive descent over the printed tree
            m = re.match(r"\s*(x\d+|\d+(?:/\d+)?|\(|[a-z]+)", t); tok = m.group(1); rest = t[m.end():]
            if tok.startswith("x"): return xs[tok], rest
            if tok == "(":  # (c + tree) or (num + tree)
                m2 = re.match(r"\s*(c|\d+(?:/\d+)?)\s*\+\s*", rest); c = sp.Float(next(it), 6) if m2.group(1) == "c" else sp.Rational(m2.group(1)); a, rest = P(rest[m2.end():]); return c + a, rest.lstrip()[1:]
            if tok == "c" or re.fullmatch(r"\d+(?:/\d+)?", tok):
                if rest.startswith("*"): c = sp.Float(next(it), 6) if tok == "c" else sp.Rational(tok); a, rest = P(rest[1:]); return c * a, rest
                return sp.Rational(tok), rest
            args, rest = [], rest[1:]
            while True:
                a, rest = P(rest); args.append(a); rest = rest.lstrip()
                if rest[0] == ")": rest = rest[1:]; break
                rest = rest[1:]
            return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul,
                        sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[tok](*args), rest
        eta = sp.Float(est[0], 6) + sum(sp.Float(est[1 + k], 6) * P(roots[perm[k]])[0] for k in range(K)); eq = sp.exp(eta) if top else eta
        v = sp.lambdify(list(xs.values()), eq, "numpy")(*Xg.T)
        if np.isfinite(v).all() and np.abs(v - fg).max() < .05 * np.abs(fg).max(): return eq
    return None

def convert(r, name):
    X, Xg, fg = data(r)
    p = X.shape[1]; xs = {f"x{k + 1}": sp.Symbol(f"x{k}", positive=bool(X[:, k].min() > 0), real=True) for k in range(p)}; est, se = r["refit"]["est"], r["refit"]["se"]
    eq = sp.sympify(r["equation"], locals=xs) if "equation" in r else from_key(r, xs, Xg, fg)
    if eq is None: return None, None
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
            if js is None: print("NOT EXPORTED", name, r.get("equation", r["key"])); continue
            json.dump(js, open(f"results/graph_models_v2/{name}.json", "w"), indent=1); k += 1
    print(k, "exported of", n, "recovered")
