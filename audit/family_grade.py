"""Grading of the family test; rules: notes/family_plan.md.
strict: all true terms, nothing false, every coefficient within 10%.  right terms: every detectable true term is in the equation and nothing false; right variables: the same for the inputs; found / false: counted per data set.
An equation is multiplied out into summands.  A summand is true if, after refitting its inner constants (limits: room), it is a combination of 1 and true terms; summands that contribute less than 1e-6 of the signal's sd are dust.
usage: family_grade.py test | grade ROWS.jsonl.. [--test-block] [--ours ARM]: with --ours also ARM against every other arm, posterior of the improvement (posterior.py), 95% interval; --development: verdict by the 80% interval    rows as in new_law_run.py; a prediction pick has own = {file: npz of family_block.py} or {expr: one equation} or {pred: npz with predictions} (on development sets also {mse_in, mse_ex}, relative to the variance of the noiseless law) instead of expr, is graded on error only and its arm ends in _own; purely linear packages write their equation in x1.. too"""
import os, sys, json, collections, importlib, multiprocessing, numpy as np, sympy as sp; from scipy.optimize import least_squares
F = importlib.import_module(os.environ.get("FAMILY", "family"))  # generator to grade against
LIMIT, TOL = 125., 1e-5
def syms(p): return sp.symbols(f"x1:{p + 1}", real=True)
def summands(e):  # multiplied out where that is possible; log of a product and a ratio with a sum above are split too
    e = sp.expand(e, trig=False, log=False, power_exp=False, power_base=False); return [t for t in sp.Add.make_args(e)]
def span(B, v): b = np.linalg.lstsq(B, v, rcond=None)[0]; r = v - B @ b; return b, float(np.abs(r).max() / (np.abs(v - v.mean()).max() + 1e-300))
def room(q, u):  # how far an inner constant may move: phase .5, other offset .1, exponent .05, multiplier a quarter of itself (so exp(.3 x) cannot shrink into a linear term)
    if any(q in a.args for f in u.atoms(sp.sin, sp.cos) for a in f.args if a.is_Add): return .5
    if any(q in a.args for a in u.atoms(sp.Add)): return .1
    return .05 if any(a.exp == q for a in u.atoms(sp.Pow)) else .25 * abs(float(q))
def match(t, xs, X, T):  # summand -> coefficients on the true terms, or None if it is false
    used = {xs.index(q) for q in t.free_symbols}; K = [i for i, q in enumerate(T) if set(q["inputs"]) <= used]
    if not K: return None
    J = sorted(used); ys = [xs[j] for j in J]; B = np.column_stack([np.ones(len(X))] + [F.value(T[i], X) for i in K]); s = B[:, 1:].std(0); B[:, 1:] /= s; c, u = t.as_independent(*ys); fl = sorted(u.atoms(sp.Float), key=float); cs = sp.symbols(f"k0:{len(fl)}"); g = sp.lambdify([cs, ys], u.xreplace(dict(zip(fl, cs))), ["numpy", "scipy"]); z = np.array([float(q) for q in fl])
    def at(th): v = np.broadcast_to(np.asarray(g(list(th), list(X[:, J].T))), len(X)); return np.nan_to_num(np.asarray(v, float) if np.isrealobj(v) else np.full(len(X), np.nan), nan=1e9, posinf=1e9, neginf=-1e9)
    with np.errstate(all="ignore"):
        v = at(z); b, r = span(B, v)
        if r > TOL and len(z) and r < 1.5:
            w = np.array([room(q, u) for q in fl])
            def res(th): v = at(th); d = v - v.mean(); n = np.sqrt((d ** 2).mean()) + 1e-300; return (v - B @ np.linalg.lstsq(B, v, rcond=None)[0]) / n
            q = least_squares(res, z, bounds=(z - w - 1e-12, z + w + 1e-12), x_scale=np.maximum(np.abs(z), 1e-2), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200); v2 = at(q.x); b2, r2 = span(B, v2); b, r = (b2, r2) if r2 < r else (b, r)
    return {i: float(c) * b[1 + j] / s[j] for j, i in enumerate(K) if abs(b[1 + j]) > 1e-6 * np.abs(b[1:]).max()} if r < TOL else None
def mild(T, got=()): S = [i for i, t in enumerate(T) if t["seen"] and t["kind"] != "lin"]; return dict(mild=len(S), mild_found=len(set(S) & set(got)))  # detectable mild terms; found = right inputs, right form, constants within the limits of room()
def grade(text, D):  # -> right, variables, found, detectable, false, errors
    M = D["meta"]; T = M["terms"]; xs = syms(M["p"]); loc = {v.name: v for v in xs}; import new_law_run as R; e = R.parse(text, "", xs); assert e.free_symbols <= set(xs); X = D["Xt"][:600]; sd = float(D["ft"].std()); used, false, sym, coef = set(), 0, 0, collections.defaultdict(float)
    err = errors(e, xs, D)
    for t in summands(e):
        if not t.free_symbols: continue
        J = sorted(xs.index(q) for q in t.free_symbols)
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(sp.lambdify([xs[j] for j in J], t, ["numpy", "scipy"])(*X[:, J].T)), len(X))
        if np.isrealobj(v) and np.isfinite(v).all() and v.std() < 1e-6 * sd: continue
        used |= set(J); m = match(t, xs, X, T); false += m is None; sym += m is None and not (len(J) == 1 and t.is_polynomial(xs[J[0]]) and sp.degree(t, xs[J[0]]) == 1)
        for i, c in (m or {}).items(): coef[i] += c
    got = {i for i, c in coef.items() if abs(c) * F.value(T[i], X).std() > 1e-6 * sd}; seen = {i for i, t in enumerate(T) if t["seen"]}; need = {j for i in seen for j in T[i]["inputs"]}; real = {j for t in T for j in t["inputs"]}
    return dict(right=seen <= got and not false, variables=need <= used <= real, strict=got == set(range(len(T))) and not false and all(abs(coef[i] - t["b"]) <= .1 * abs(t["b"]) for i, t in enumerate(T)), found=len(seen & got), detectable=len(seen), extra_true=len(got - seen), false=int(false), false_sym=int(sym), n_inputs=len(used), **mild(T, got)) | err
def errors(e, xs, D):
    J = sorted(xs.index(q) for q in e.free_symbols); g = sp.lambdify([xs[j] for j in J], e, ["numpy", "scipy"]); o = {}
    for c, X, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(g(*X[:, J].T)), f.shape); ok = np.isrealobj(v) and np.isfinite(v).all(); o |= {f"mse_{c}": min(1., float(np.mean((v - f) ** 2) / f.var())) if ok else 1., f"mae_{c}": min(1., float(np.mean(np.abs(v - f)) / np.mean(np.abs(f - np.median(f))))) if ok else 1.}
    return o
def one(r):
    D = F.draw(r["seed"]); M = D["meta"]; o = {k: r[k] for k in ("seed", "arm", "secs", "status")} | {k: M[k] for k in ("cell", "p", "N", "k", "m", "noise", "rho")}
    if r["status"] != "ok" or r["secs"] > LIMIT and not (r["arm"].startswith("tabpfn") and r.get("late")):  # TabPFN is a reference outside the ranking: late rows are kept and marked
        return o | dict(right=False, variables=False, strict=False, found=0, detectable=sum(t["seen"] for t in M["terms"]), extra_true=0, false=0, false_sym=0, n_inputs=0, **mild(M["terms"]), mse_in=1., mse_ex=1., mae_in=1., mae_ex=1., failed=True)
    if r.get("own") and "file" in r["own"]: import family_block as FB; r = r | dict(own=FB.own_errors(D, os.path.join(r["dir"], r["own"]["file"]), r["seed"], r["arm"]))  # the errors are computed here, from the returned model
    if r.get("own") and "pred" in r["own"]: import family_block as FB; r = r | dict(own=FB.pred_errors(D, os.path.join(r["dir"], r["own"]["pred"]), r["seed"], r["arm"]))
    if r.get("own") and "expr" in r["own"]: import new_law_run as R; xs = syms(M["p"]); e = R.parse(r["own"]["expr"], "", xs); assert e.free_symbols <= set(xs); r = r | dict(own=errors(e, xs, D))
    if r.get("own"): return o | dict(right=False, variables=False, strict=False, found=0, detectable=sum(t["seen"] for t in M["terms"]), extra_true=0, false=0, false_sym=0, n_inputs=0, **mild(M["terms"]), failed=False) | {k: min(1., float(r["own"][k])) for k in ("mse_in", "mse_ex")}  # prediction pick: errors only
    return o | grade(r["expr"], D) | dict(failed=False)
def counts(a, V):
    if a.endswith("_own"): return "| - | - | - | - | - |"
    return f"| {sum(q['right'] for q in V)} | {sum(q['variables'] for q in V)} | {sum(q['strict'] for q in V)} | {sum(q['found'] for q in V)} of {sum(q['detectable'] for q in V)} | {np.mean([q['false'] for q in V]):.2f} |"
def versus(Q, us):
    by = collections.defaultdict(dict)
    for q in Q: by[q["arm"]][q["seed"]] = q
    import posterior as PO; level = .8 if "--development" in sys.argv else .95
    for m, kind, name in (("right", "rate", "RIGHT TERMS, improvement in points of 100"), ("mse_in", "error", "SQUARED ERROR IN RANGE, improvement (positive = ours lower)")):  # the two main goals, equal rank
        print(f"\n{name}; amount {PO.AMOUNT[kind]}, verdict by the {level:.0%} interval\n| rival | {PO.HEAD} |\n|" + "---|" * 6)
        for a in by:
            if a == us or m == "right" and a.endswith("_own"): continue
            K = sorted(by[a]); assert set(K) <= set(by[us]), (a, "not the same data sets"); A, B = ([by[q][k][m] for k in K] for q in (us, a)); print(f"| {a} | {PO.show(PO.rate(A, B) if m == 'right' else PO.error(np.subtract(B, A)), kind, level)} |")
    f = lambda z, m=1, d=3: "{:+.{d}f} [{:+.{d}f}, {:+.{d}f}]".format(*(m * np.percentile(z, [50, 2.5, 97.5])), d=d)
    print("\nBy part, improvement [95% interval]; described, no verdict\n| part | rival | n | squared error in range | extrapolation | right terms, points of 100 |\n|" + "---|" * 6)
    for part in dict.fromkeys(q["cell"] for q in Q):
        for a in by:
            K = sorted(k for k in by[a] if by[a][k]["cell"] == part)
            if a == us or len(K) < 5: continue
            E = [f(PO.error([by[a][k][m] - by[us][k][m] for k in K])) for m in ("mse_in", "mse_ex")]; print(f"| {part} | {a} | {len(K)} | {E[0]} | {E[1]} | {'-' if a.endswith('_own') else f(PO.rate([by[us][k]['right'] for k in K], [by[a][k]['right'] for k in K]), 100, 0)} |")
def secondary(Q, us=None):  # declared secondary measures of TEST 1
    by = collections.defaultdict(dict)
    for q in Q:
        if not q["arm"].endswith("_own"): by[q["arm"]][q["seed"]] = q
    sets = dict(a=lambda q: q["cell"] == "M" and q["k"] >= 2 and q["mild"], b=lambda q: q["cell"] == "L"); val = dict(a=lambda q: q["mild_found"] / q["mild"], b=lambda q: float(q["false_sym"]))
    def test(n, a):
        if us is None or a == us: return "-"
        K = [k for k, q in by[a].items() if sets[n](q)]; d = [val[n](by[us][k]) - val[n](by[a][k]) for k in K]; import posterior as PO; z = PO.error(d); return "{:+.2f} [{:+.2f}, {:+.2f}]".format(*np.percentile(z, [50, 2.5, 97.5]))
    print("\n(a) M sets with 2 or more linear terms and a detectable mild term; (b) L sets\n| arm | (a) sets | mild terms found | mean share | ours - it | false symbolic per set | (b) sets | false symbolic per set | sets with one | ours - it |\n|" + "---|" * 10)
    for a in by: A, B = ([q for q in by[a].values() if sets[n](q)] for n in "ab"); print(f"| {a} | {len(A)} | {sum(q['mild_found'] for q in A)} of {sum(q['mild'] for q in A)} | {np.mean([val['a'](q) for q in A]):.2f} | {test('a', a)} | {np.mean([q['false_sym'] for q in A]):.2f} | {len(B)} | {np.mean([q['false_sym'] for q in B]):.2f} | {sum(q['false_sym'] > 0 for q in B)} | {test('b', a)} |") if A and B else None
def dense(Q, us=None):  # the dense block: D has no large term; X and S have some
    V = collections.defaultdict(dict); [V[q["arm"]].__setitem__(q["seed"], q) for q in Q]; R = V["ridge_own"]; carry = {}; assert R, "needs the ridge rows of family_floor.py"
    for s in R: carry[s] = F.draw(s)["meta"]["carrying"]
    print("\n| arm | squared error, all | dense only (D) | with large terms (X, S) | large terms found | false symbolic terms per set | inputs used / carrying, D, median | short law for a dense truth |\n|" + "---|" * 8)
    for a, v in V.items():
        v = {s: q for s, q in v.items() if s in R}; e = lambda c: np.mean([q["mse_in"] for q in v.values() if q["cell"] in c]); own = a.endswith("_own"); D_ = [s for s, q in v.items() if q["cell"] == "D"]
        print(f"| {a} | {e('DXS'):.4f} | {e('D'):.4f} | {e('XS'):.4f} | " + ("- | - | - | -" if own else f"{sum(q['found'] for q in v.values())} of {sum(q['detectable'] for q in v.values())} | {np.mean([q['false_sym'] for q in v.values()]):.2f} | {np.median([v[s]['n_inputs'] / carry[s] for s in D_]):.2f} | {sum(v[s]['n_inputs'] < .1 * carry[s] and v[s]['mse_in'] > R[s]['mse_in'] + .05 for s in D_)} of {len(D_)}") + " |")
def close(Q, us, margin=.02):  # (c)
    V = collections.defaultdict(dict); [V[q["arm"]].__setitem__(q["seed"], q["mse_in"]) for q in Q if q["cell"] == "L"]; print(f"\n(c) L sets, mse_in, ours - it; close = upper end below {margin}\n| arm | sets | difference | 95% interval | |\n|" + "---|" * 5)
    for a in V:
        if a != us and "_x" in a: d = np.array([V[us][k] - v for k, v in V[a].items()]); import posterior as PO; lo, hi = np.percentile(PO.error(d), [2.5, 97.5]); print(f"| {a} | {len(d)} | {d.mean():+.4f} | {lo:+.4f} to {hi:+.4f} | {'close' if hi < margin else 'not shown to be close'} |")
def test():
    out = collections.Counter(); rng = np.random.default_rng(0)
    for s in range(810_000, 810_060):
        D = F.draw(s); M = D["meta"]; T = M["terms"]; tx = lambda q, f=1., h=1.: f"{q['b'] * f!r}*" + ("x{}/x{}".format(*[j + 1 for j in q["inputs"]]) if q["kind"] == "ratio" else F.TXT[q["kind"]].format(*[j + 1 for j in q["inputs"]], w=(q["w"] or 0) * h)); J = lambda Q, *a: " + ".join(["0.123"] + [tx(q, *a) for q in Q])
        g = grade(D["truth"], D); assert g["mild_found"] == g["mild"] == sum(t["seen"] and t["kind"] != "lin" for t in T) and not g["false_sym"] and g["right"] and g["variables"] and g["strict"] and not g["false"] and g["mse_in"] < 1e-12 and g["mse_ex"] < 1e-12, (s, g); out["truth"] += 1
        g = grade(J(T, .9, 1.03), D); assert g["right"] and g["variables"], (s, "constants moved", g); out["constants moved"] += 1
        S = [t for t in T if t["seen"]]; g = grade(J(S), D); assert g["right"] and g["variables"] and g["found"] == len(S) and g["strict"] == (len(S) == len(T)), (s, "detectable only", g); out["detectable only"] += 1
        if S: g = grade(J([t for t in T if t is not S[0]]), D); assert not g["right"] and g["found"] == len(S) - 1, (s, "one missing", g); out["one missing"] += 1
        free = [j for j in range(M["p"]) if j not in {i for t in T for i in t["inputs"]}]
        if free: g = grade(D["truth"] + f" + {float(M['sd'] * .1)!r}*x{int(rng.choice(free)) + 1}", D); assert not g["right"] and not g["variables"] and g["false"] == 1 and not g["false_sym"], (s, "false input", g); out["false input"] += 1
        a = T[0]["inputs"][0] + 1; g = grade(D["truth"] + f" + {float(.1 * D['ft'].std())!r}*exp(0.3*x{a})", D); assert not g["right"] and g["variables"] and g["false"] == g["false_sym"] == 1, (s, "false form", g); out["false form"] += 1
    D = F.draw(810_006); g = grade("0.6305*(x85 - 0.55*x132) + 1e-9*x7", D); assert g["right"] and g["found"] == 2, g; 
    D = F.draw(810_064); L = "-0.3797*x51 - 0.6276*x480"
    for x, r in ((" + 0.47*x527", True), (" + 0.45*x527**1.04", True), (" + 0.3*x527**1.3", False), (" + 0.47*log(x527)", False), (" + 0.47*x527 + 0.05*x51*x527", False), ("", False), (" + 1.4*log(exp(0.33*x527))", True), (" + 1/(x527 - 1)", False)): assert grade(L + x, D)["right"] == r, x
    print(dict(out)); print("test ok")
if __name__ == "__main__":
    if sys.argv[1] == "test": test()
    if sys.argv[1] == "grade":
        R = [json.loads(l) | dict(dir=os.path.dirname(os.path.abspath(f))) for f in sys.argv[2:] if f.endswith(".jsonl") for l in open(f)]; assert not any(r["seed"] in F.TEST and "mse_in" in (r.get("own") or {}) for r in R), "in a test the errors are computed here"; assert len({(r["arm"], r["seed"]) for r in R}) == len(R) and ("--test-block" in sys.argv) == any(r["seed"] in F.TEST for r in R)
        if "--test-block" in sys.argv: assert all({r["seed"] for r in R if r["arm"] == a} == set(F.TEST) for a in {r["arm"] for r in R}), "an arm lacks data sets: nothing is graded"
        with multiprocessing.Pool(4) as P: Q = P.map(one, R, chunksize=2)
        print("| part | arm | n | right terms | right variables | strict | found of detectable | false per set | mse_in | mse_ex | failed |\n|" + "---|" * 11)
        for n, f in (("all", lambda q: True), *((c, lambda q, c=c: q["cell"] == c) for c in dict.fromkeys(q["cell"] for q in Q)), ("N < p", lambda q: q["N"] < q["p"]), ("> 8 linear", lambda q: q["k"] > 8)):
            for a in dict.fromkeys(q["arm"] for q in Q): V = [q for q in Q if q["arm"] == a and f(q)]; print(f"| {n} | {a} | {len(V)} {counts(a, V)} {np.mean([q['mse_in'] for q in V]):.4f} | {np.mean([q['mse_ex'] for q in V]):.4f} | {sum(q['failed'] for q in V)} |") if V else None
        us = sys.argv[sys.argv.index("--ours") + 1] if "--ours" in sys.argv else None; (dense if hasattr(F, "CELL") and "D" in F.CELL else secondary)(Q, us); us and (close(Q, us) if any(q["cell"] == "L" for q in Q) else None, versus(Q, us))
