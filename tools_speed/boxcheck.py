"""Interval check: is a fitted formula finite on the whole box of the training inputs?  Measured on stored domain-rule MAPs (constants refit as grid_mae.refit does).
usage (cwd = grid-mae checkout): python boxcheck.py classic | new_forms | fair_term | random  -> one row per MAP: correct (the suite's own exact flag), finite_box, the offending node."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import json, numpy as np, graph_eml as G, bench_unified as U, rand_diag as RD
def iv(e, lo, hi):  # interval of a frozen tree over the box, or the name of the first node that is not finite somewhere on it (conservative: x - x is not [0, 0])
    o = e[0]
    if o == "x": return lo[e[1]], hi[e[1]]
    if o == "1": return 1., 1.
    A = [iv(c, lo, hi) for c in G.kids(e)]
    if any(isinstance(a, str) for a in A): return next(a for a in A if isinstance(a, str))
    sn = lambda a, b: (-1. if np.ceil((a + np.pi / 2) / (2 * np.pi)) <= np.floor((b + np.pi / 2) / (2 * np.pi)) else min(np.sin(a), np.sin(b)), 1. if np.ceil((a - np.pi / 2) / (2 * np.pi)) <= np.floor((b - np.pi / 2) / (2 * np.pi)) else max(np.sin(a), np.sin(b)))  # exact range of sin on [a, b]
    (a, b), (c, d) = A[0], A[-1]; pr = lambda a, b, c, d: (min(a * c, a * d, b * c, b * d), max(a * c, a * d, b * c, b * d)); k = float(e[2]) if o in ("sc", "sh") else 0
    if o == "ln" and a <= 0 or o == "sqrt" and a < 0 or o == "inv" and a <= 0 <= b or o in ("div", "eml") and (c <= 0 <= d if o == "div" else c <= 0) or o in ("exp", "eml") and b > 700: return o
    return dict(sq=lambda: (0. if a <= 0 <= b else min(a * a, b * b), max(a * a, b * b)), cube=lambda: (a ** 3, b ** 3), sqrt=lambda: (a ** .5, b ** .5), inv=lambda: (1 / b, 1 / a), neg=lambda: (-b, -a), exp=lambda: (np.exp(a), np.exp(b)),
                ln=lambda: (np.log(a), np.log(b)), sin=lambda: sn(a, b), cos=lambda: sn(a + np.pi / 2, b + np.pi / 2), sc=lambda: (min(k * a, k * b), max(k * a, k * b)), sh=lambda: (k + a, k + b), add=lambda: (a + c, b + d), sub=lambda: (a - d, b - c),
                mul=lambda: pr(a, b, c, d), div=lambda: pr(a, b, 1 / d, 1 / c), eml=lambda: (np.exp(a) - np.log(d), np.exp(b) - np.log(c)))[o]()
def bad(st, X): return next((r for e, th in st.items() if isinstance(r := iv(G.frz(e, iter(th)), X.min(0), X.max(0)), str)), None)
if __name__ == "__main__":
    s = sys.argv[1]; import bench_classic as BC, rand_like as L, bench_rand as BR, grid_mae as GM
    if s == "classic": J = [(BC.data(r["target"], r["lvl"], r["seed"])[:2], r["rule_key"], r["rule_noise"], r["rule_recovered"], (r["target"], r["lvl"], r["seed"])) for r in map(json.loads, open("results/v2_classic.jsonl"))]
    elif s == "random": J = [((D["X"], D["y"]), r["rule_key"], r["rule_noise"], r["rule_strict"], (r["suite"], r["seed"])) for r in map(json.loads, open("results/rand_102_7f6ec0d.jsonl")) if "rule_key" in r for D in [(BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"])]]
    else: J = [(L.cell(s, r["index"])[:2], r["rule_key"], r["rule_noise"], r["rule_strict"], (r["law"], r.get("lvl"), r["seed"])) for r in map(json.loads, open("results/rand_like.jsonl")) if r["cell"] == s and "rule_key" in r]
    for (X, y), key, nz, ok, name in J:
        m = G.Model(X, y, nz); m.Pf = X[:48]; top, T = RD.parse(key); st = m.state(top, [(t, None) for t in T])
        print(json.dumps(dict(suite=s, name=name, correct=bool(ok), pole=bad(st, X) if np.isfinite(st.lp) else "no fit", key=key[:200])), flush=True)
