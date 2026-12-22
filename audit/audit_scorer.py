"""Check 2. Feed the true equation, in a package's own output format, to every scorer; then near misses. usage: cd grid-linear checkout; python audit_scorer.py
Scorers: RB = rand_base.score (new_forms, fair_term, random), CL = baselines_fm.consts_err (classic), BL = bl_grid.exact (wide, autofe, odd, poisson, ode), V2 = bench_unified.check on the same structure in v2's trees.
Forms per law: constants off by 1e-9 / 1e-2 (relative), then + 1e-3 * junk term, + 1e-3 * junk inside a factor, a fixed wrong exponent, a missing free constant."""
import sys, os, types, json, collections; sys.path.insert(0, os.getcwd()); sys.modules["bench"] = types.SimpleNamespace(TARGETS={})
import numpy as np, sympy as sp, rand_base as RB, bl_grid as BL, baselines_fm as F, bench_classic as BC, bench_unified as U, graph_eml as G
np.seterr(all="ignore"); x = RB.SYM(4); X1, X2, X3, X4 = x; f_ = sp.Float; E, S, C, L, Q = sp.exp, sp.sin, sp.cos, sp.log, sp.sqrt; t = [("x", j) for j in range(4)]
# law -> (truth as a function of perturbation d -> expression, wrong-exponent form, v2 (top, trees) for truth)
T = {"gravity G m1 m2/r^2": (lambda d: f_(6.674 * d) * X1 * X2 / X3 ** 2, f_(6.7) * X1 * X2 / X3 ** 3, (0, [("div", ("mul", t[0], t[1]), ("sq", t[2]))])),
     "kinetic m v^2/2": (lambda d: f_(.5 * d) * X1 * X2 ** 2, f_(.5) * X1 * X2 ** 3, (0, [("mul", t[0], ("sq", t[1]))])),
     "Kepler T = 2pi sqrt(a^3/(G M))": (lambda d: f_(2 * np.pi / 6.674 ** .5 * d) * X1 ** f_(1.5 * d) / Q(X2), f_(2.4) * X1 ** 2 / Q(X2), (1, [("ln", t[0]), ("ln", t[1])])),
     "oscillator A cos(1.5 t)": (lambda d: X1 * C(f_(1.5 * d) * X2), X1 ** 2 * C(f_(1.5) * X2), (0, [("mul", t[0], ("cos", ("sc", t[1])))])),
     "Michaelis-Menten 2 S/(0.5 + S)": (lambda d: f_(2 * d) * X1 / (X1 + f_(.5 * d)), f_(2.) * X1 ** 2 / (X1 + f_(.5)), (0, [("inv", ("sh", t[0]))])),
     "Gaussian exp(-x^2/2)": (lambda d: E(-f_(.5 * d) * X1 ** 2), E(-f_(.5) * X1 ** 3), (1, [("sq", t[0])])),
     "logistic 10/(1 + 9 exp(-0.8 t))": (lambda d: f_(10. * d) / (f_(9. * d) * E(-f_(.8 * d) * X1) + 1), f_(10.) / (f_(9.) * E(-f_(.8) * X1 ** 2) + 1), (0, [("inv", ("sh", ("exp", ("sc", t[0]))))])),
     "x^2 + y^2": (lambda d: X1 ** 2 + f_(1. * d) * X2 ** 2, X1 ** 2 + X2 ** 3, (0, [("sq", t[0]), ("sq", t[1])]))}
def rb(e, D): ok, err, n = RB.score(e, D); return ok
def table():
    n = collections.Counter()
    for name, (tr, wrong, (top, tree)) in T.items():
        X, y, Xg, fg = BC.data(name, .05, 0); p = X.shape[1]; D = dict(X=X, y=y, Xt=Xg, ft=fg); e0 = tr(1 + 1e-2); last = x[p - 1]
        forms = {"truth 1e-9": (tr(1 + 1e-9), 1), "truth 1e-2": (e0, 1), "truth + c": (e0 + f_(.01), 1), "+ junk term": (e0 + f_(1e-3) * L(last), 0), "* (1 + junk)": (e0 * (1 + f_(1e-3) * L(last)), 0), "wrong exponent": (wrong, 0)}
        for k, (e, want) in forms.items():
            got = dict(RB=rb(e, D), CL=bool(F.consts_err(e, F.SYM(p), Xg, fg)[0]), BL=BL.exact(e, Xg, fg, 1e-6))
            for s, g in got.items():
                n[k, s, bool(g) == bool(want)] += 1
                if bool(g) != bool(want): print("MISMATCH", s, "|", name, "|", k, "| want", want, "got", bool(g), "|", str(e)[:90])
        trees = tuple(sorted(map(G.canon, tree), key=repr)); M = G.Model(X, y)
        for k, tt, want in (("truth", trees, 1), ("+ junk term", trees + (("ln", t[p - 1]),), 0), ("+ junk sh", tuple(("mul", a, ("sh", t[p - 1])) for a in trees[:1]) + trees[1:], 0)):
            if (len(set(tt)) < len(tt)): continue
            nt = sum(map(G.nth, tt)); th = np.concatenate([np.ones(0)] + [np.full(G.nth(a), .7) for a in tt]) if nt else np.ones(0)
            best = max((M.fit(top, tt, np.array(z, float) if nt else np.ones(0)) for z in ([.5] * nt, [-.8] * nt, [1.5] * nt, [.1] * nt)), key=lambda r: r[0]) if nt else M.fit(top, tt, np.ones(0))
            st = types.SimpleNamespace(top=top, trees=tt, v=best[1]); ok = best[1] is not None and U.check(dict(st=st, m=M), Xg, fg, 1e-6)[0]; n["v2 " + k, "V2", bool(ok) == bool(want)] += 1
            if bool(ok) != bool(want): print("MISMATCH V2 |", name, "|", k, "| want", want, "got", ok)
    for k in sorted(n): print(k, n[k])
table()
