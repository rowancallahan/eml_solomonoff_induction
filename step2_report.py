"""Step 2 of notes/theory.md.   python step2_report.py rows RULES STEP2 OUT.jsonl | marks OUT.jsonl GRADES.jsonl..      rows: arm base from rules_run.py (the same code and settings), the other arms from step2_run.py, 112 seeds; marks: after step2_grade.py"""
import sys, json, glob, pickle, collections, numpy as np; from fractions import Fraction
SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]
if sys.argv[1] == "rows":
    import sympy as sp, model as M
    def sym(e, xs, th):
        if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
        if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(float(next(th)), 17); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
        a = [sym(c, xs, th) for c in e[1:]]
        return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul, sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
    def text(top, T, v): xs = sp.symbols("x1:1001", real=True); it = iter(v[1 + len(T):]); F = lambda c: sp.Float(float(c), 17); e = F(v[0]) + sum(F(b) * sym(t, xs, it) for b, t in zip(v[1:], T)); return str(sp.exp(e) if top else e)
    out = []
    for s in SEEDS:
        R = pickle.load(open(f"{sys.argv[2]}/{s}.pkl", "rb")); w = max(R, key=lambda n: R[n]["logZ"]); top, T, _, _, v = R[w]["st"]; out.append(dict(seed=s, arm="base", secs=sum(r["secs"] for r in R.values()), status="ok", expr=text(top, T, v), trees=repr((top, T)), big=[]))
    for f in sorted(glob.glob(sys.argv[3] + "/*.json")): r = json.load(open(f)); T = eval(r["trees"], dict(Fraction=Fraction)); out.append(dict(seed=r["seed"], arm=r["arm"], secs=r["secs"], status="ok", expr=text(r["top"], T, r["v"]), trees=repr((r["top"], T)), big=r["big"]))
    n = collections.Counter(r["arm"] for r in out); assert set(n.values()) == {112} and n["base"] == 112, n; open(sys.argv[4], "w").write("".join(json.dumps(r) + "\n" for r in out)); print(dict(n))
else:
    E = {(r["arm"], r["seed"]): r for r in map(json.loads, open(sys.argv[2]))}; Q = {(q["arm"], q["seed"]): q for f in sys.argv[3:] for q in map(json.loads, open(f))}; assert set(E) == set(Q), (len(E), len(Q))
    m = lambda a, k: np.array([Q[a, s][k] for s in SEEDS], float); b, r0 = m("base", "mse_in"), m("base", "right"); print("| arm | other equation | right terms (base %d) | lost : gained | median ratio of errors | mean capped error minus base (base %.4f) | error more than .05 worse : better | longest fit, s |\n|" % (r0.sum(), b.mean()) + "---|" * 8)
    for a in ("start", "all", "plus1", "minus1", "w3", "w7", "nest1", "nest2", "nest4", "nest12", "hyper"):
        if (a, SEEDS[0]) not in E: continue
        e, r = m(a, "mse_in"), m(a, "right"); d = e - b; print(f"| {a} | {sum(E[a, s]['trees'] != E['base', s]['trees'] for s in SEEDS)} | {r.sum():.0f} | {(r < r0).sum()} : {(r > r0).sum()} | {np.median((e + 1e-12) / (b + 1e-12)):.4f} | {d.mean():+.4f} | {(d > .05).sum()} : {(d < -.05).sum()} | {max(E[a, s]['secs'] for s in SEEDS):.0f} |")
        if a in ("start", "all", "nest1", "nest2", "nest4", "nest12", "hyper"): print("   mark:", "MET" if r.sum() >= r0.sum() - 2 and np.median((e + 1e-12) / (b + 1e-12)) <= 1.02 and d.mean() <= .01 else "FAILED")
    print("changed answers with a column above 1e6 (arm, set, largest column, error, base error, equation):"); [print("  ", a, s, f"{max(E[a, s]['big']):.1e} {Q[a, s]['mse_in']:.3f} {Q['base', s]['mse_in']:.3f}", E[a, s]["expr"][:300]) for a in ("start", "all") for s in SEEDS if (a, s) in E and E[a, s]["trees"] != E["base", s]["trees"] and max(E[a, s]["big"], default=0) > 1e6]
