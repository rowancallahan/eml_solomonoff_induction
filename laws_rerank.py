"""The 50 laws with constants: stored equations of rules_run.py ranked again under one changed rule each.   python laws_rerank.py BLOCK_DIR OUT_OF_RULES_RUN k/n > ROWS | report ROWS..
Arms: cauchy 5, 25 (constants: evidence.py, equations with a free constant within 12 nats of the best; error above .1 nats: today's score stays), nest 2, 4, hyper (prior on g).  Every arm and today: best finite kept equation, then the intercept test.
Right: the equation's FORM, its numbers refitted to the noiseless law on 2,000 new points, is within 1e-4 of the largest value everywhere, no term about 0 (bench_unified.check).  Error: squared error on these points / variance of the law, at most 1."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, pickle, time, collections, numpy as np, model as M, infer, bench_unified as U, evidence as E, sympy as sp
ARMS = ("today", "cauchy 5", "cauchy 25", "nest 2", "nest 4", "hyper")
def inner(e, inside=False):  # operators inside another operator of the same term, as the entry `nest` counts them: c * and c + are looked through; sums at the top separate terms
    if e.is_number or e.is_Symbol: return 0
    if e.is_Add: v = [a for a in e.args if not a.is_number]; return sum(inner(a, inside or False) for a in v) + (inside and len(v) > 1) * (len(v) - 1)
    if e.is_Mul: v = [a for a in e.args if not a.is_number]; k = len(v) > 1; return sum(inner(a, inside or k) for a in v) + (inside * (len(v) - 1) if k else 0) + (len(v) - 2 if k and not inside else 0)
    return int(inside) + sum(inner(a, True) for a in e.args)
if sys.argv[1] != "report":
    B, OUT = sys.argv[1:3]; k, n = map(int, sys.argv[3].split("/")); T = {t["seed"]: t for t in json.load(open(B + "/block_truths.json"))}; z = np.load(B + "/block.npz")
    for f in sorted(glob.glob(OUT + "/*.pkl"))[k::n]:
        s = int(os.path.basename(f)[:-4]); assert 850000 <= s < 850360; R = pickle.load(open(f, "rb")); w = max(R, key=lambda q: R[q]["logZ"]); X, y = z[f"{s}_X"], z[f"{s}_y"]; m = infer.Model(X, y, w); C = [M.State(*q[:5]) for q in R[w]["kept"] if q[5]]; p = X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", positive=True); truth = sp.sympify(T[s]["truth"], locals={str(x): x for x in xs} | dict(square=lambda a: a ** 2)); X2 = np.random.default_rng(s).uniform(.5, 5., (2000, p)); g = np.broadcast_to(sp.lambdify(xs, truth, "numpy")(*X2.T), 2000).astype(float); fit = np.broadcast_to(sp.lambdify(xs, truth, "numpy")(*X.T), len(y)); assert np.corrcoef(fit, y)[0, 1] > .9
        lp = np.array([c.lp for c in C]); L = {"today": lp}; kept = {}; t0 = time.process_time()
        for a, c in (("cauchy 5", 5.), ("cauchy 25", 25.)):
            l = lp.copy(); kept[a] = 0
            for i in np.flatnonzero(lp > lp.max() - 12):
                if any(map(M.nth, C[i].trees)) and not (w == "lognormal" and not C[i].top):
                    v, e = E.accurate(m, C[i], c)
                    if e <= .1: l[i] = C[i].lpr + v
                    else: kept[a] += 1
            L[a] = l
        for d in (2., 4.): P = M.Prior(nest=d); L[f"nest {d:.0f}"] = np.array([c.lp - M.LN2 * (M.bits(c.trees, p, m.w, P) - M.bits(c.trees, p, m.w)) for c in C])
        h = M.Model(X, y, w, prior=dict(g="hyper")); nd = [len(c.v) - 1 for c in C]; N = len(y); rss = [np.expm1(((N - 1 - d) * np.log1p(N) - 2 * (c.lev - m.c0)) / (N - 1)) / N * m.zz for c, d in zip(C, nd)]; L["hyper"] = np.array([h.lev(max(r, 1e-15 * m.zz), d) + c.lpr for r, d, c in zip(rss, nd, C)])
        i0 = int(np.argmax(lp)); done = {}
        for a in ARMS:
            i = int(np.argmax(L[a]))
            if i not in done: st = m.icept(C[i]); ok = U.check(dict(st=st, m=m), X2, g, 1e-4)[0]; done[i] = bool(ok), float(min(1., np.mean((U.pred(st, X2) - g) ** 2) / g.var())), "exp: " * st.top + " + ".join(map(M.show, st.trees)), sum(map(M.nth, st.trees))
            print(json.dumps(dict(seed=s, arm=a, right=done[i][0], err=done[i][1], eq=done[i][2], constants=done[i][3], changed=i != i0, truth=str(T[s]["truth"]), inner=int(inner(truth)), noise=w, kept=kept.get(a, 0), anyright=None)), flush=True)
        best = [i for i in np.argsort(-lp)[:60] if i in done and done[i][0] or i not in done and U.check(dict(st=C[i], m=m), X2, g, 1e-4)[0]][:1]; print(json.dumps(dict(seed=s, arm="first right one", rank=int(np.flatnonzero(np.argsort(-lp) == best[0])[0]) if best else -1, behind=float(lp.max() - lp[best[0]]) if best else None)), flush=True)
else:
    Q = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; I = {(q["seed"], q["arm"]): q for q in Q}; S = sorted({s for s, _ in I}); F = {s: I[s, "first right one"] for s in S}
    for n, V in (("all", S), ("truth with at most 1 inner operator", [s for s in S if I[s, "today"]["inner"] <= 1]), ("truth with 2 or more", [s for s in S if I[s, "today"]["inner"] > 1])):
        print(f"\n**{n}: {len(V)} laws**\n| arm | right | changed answers | won : lost | mean error (median) | change of the mean (error) | better : worse by .001 |\n|" + "---|" * 7)
        for a in ARMS: r = lambda s, a=a: I[s, a]["right"]; e = np.array([I[s, a]["err"] for s in V]); d = e - np.array([I[s, "today"]["err"] for s in V]); print(f"| {a} | {sum(map(r, V))} | {sum(I[s, a]['changed'] for s in V)} | {sum(r(s) and not r(s, 'today') for s in V)} : {sum(r(s, 'today') and not r(s) for s in V)} | {e.mean():.4f} ({np.median(e):.5f}) | {d.mean():+.4f} ({d.std() / len(d) ** .5:.4f}) | {(d < -.001).sum()} : {(d > .001).sum()} |")
    print("\nright form not first but among the best 60 scored:", [(s, F[s]["rank"], round(F[s]["behind"], 1)) for s in S if F[s]["rank"] > 0], "; right form never among them:", sum(F[s]["rank"] < 0 for s in S), "; scores kept because of the integral's error:", {a: sum(I[s, a]["kept"] for s in S) for a in ("cauchy 5", "cauchy 25")})
    for s in S:
        for a in ARMS[1:]:
            if I[s, a]["changed"]: print(f"{s} {a}: {I[s, 'today']['eq']} -> {I[s, a]['eq']}; right {int(I[s, 'today']['right'])} -> {int(I[s, a]['right'])}, error {I[s, 'today']['err']:.5f} -> {I[s, a]['err']:.5f}; truth {I[s, a]['truth']}")
