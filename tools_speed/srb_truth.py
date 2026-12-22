"""SRBench problems another method has right and we have not: one budgeted fit of the code under test, then the true law scored in the same model (same data, same noise model as the answer, constants fitted). No search for the truth.
usage (cwd = checkout of origin/srbench with data/srbench_raw): python srb_truth.py CODE_DIR PROBLEM NOISE REF_SECONDS HOST_FACTOR -> one JSON row
verdict: found (SRBench check on the cleaned model and r2_clean > .9999) | search (the truth scores higher than the answer) | prior (the answer scores higher) | excluded (the model gives the true structure no finite score, from its fixed starts or from the true constants). d_ev, d_price: truth minus answer in log evidence and in log prior (nats)."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path[:0] = [sys.argv[1], os.getcwd()]; import json, time, resource, numpy as np, sympy as sp, srbench as S, bench_unified as U, bench_suites as BS, graph_eml as G
x = [("x", j) for j in range(9)]; M = lambda *a: a[0] if len(a) == 1 else ("mul", a[0], M(*a[1:])); c = lambda e: ("sc", e); sh = lambda e, k=None: ("sh", e) if k is None else ("sh", e, k); u = lambda o, e: (o, e); D = lambda a, b: ("div", a, b)
wt, sn = u("cos", M(x[1], x[2])), lambda e: u("sin", e)   # every entry: [(top, roots)] alternatives of the same law; the best-scoring one counts
T = {"feynman_III_14_14": [(0, [M(x[0], u("exp", D(M(x[1], x[2]), M(x[3], x[4])))), x[0]])],
     "feynman_II_6_15b": [(0, [D(M(x[1], sn(x[2]), u("cos", x[2])), M(x[0], u("cube", x[3])))]), (0, [D(M(x[1], sn(c(x[2]))), M(x[0], u("cube", x[3])))])],
     "feynman_I_12_11": [(0, [M(x[0], x[1]), M(x[0], x[2], x[3], sn(x[4]))])],
     "feynman_I_24_6": [(0, [M(x[0], u("sq", x[3]), u("sq", x[1])), M(x[0], u("sq", x[3]), u("sq", x[2]))])],
     "feynman_I_30_3": [(0, [M(x[0], u("sq", D(sn(c(M(x[1], x[2]))), sn(c(x[1])))))]), (1, [u("ln", x[0]), u("ln", sh(u("neg", u("cos", M(x[1], x[2]))), "1")), u("ln", sh(u("neg", u("cos", x[1])), "1"))])],
     "feynman_I_39_22": [(0, [D(M(x[0], x[1], x[3]), x[2])]), (1, [u("ln", x[0]), u("ln", x[1]), u("ln", x[2]), u("ln", x[3])])],
     "feynman_I_44_4": [(0, [M(x[0], x[1], x[2], u("ln", D(x[4], x[3])))])],
     "feynman_I_50_26": [(0, [M(x[0], wt), M(x[0], x[3], u("sq", wt))])],
     "feynman_test_1": [(1, [u("ln", x[j]) for j in range(6)] + [u("ln", sn(c(x[6])))]), (0, [D(u("sq", M(x[0], x[1], x[2], x[3], x[4])), M(u("sq", x[5]), u("sq", u("sq", sn(c(x[6]))))))])],
     "feynman_test_18": [(0, [D(u("sq", x[3]), x[0]), D(M(u("sq", x[4]), x[1]), M(u("sq", x[2]), x[0]))])],
     "strogatz_bacres1": [(0, [D(M(x[0], x[1]), sh(u("sq", x[0]))), x[0]])], "strogatz_bacres2": [(0, [D(M(x[0], x[1]), sh(u("sq", x[0])))])],
     "strogatz_barmag1": [(0, [sn(x[0]), sn(("sub", x[0], x[1]))])],
     "strogatz_predprey1": [(0, [x[0], u("sq", x[0]), D(M(x[0], x[1]), sh(x[0], "1"))]), (0, [x[0], u("sq", x[0]), D(M(x[0], x[1]), sh(x[0]))])],
     "strogatz_predprey2": [(0, [D(M(x[0], x[1]), sh(x[0], "1")), u("sq", x[1])]), (0, [D(M(x[0], x[1]), sh(x[0])), u("sq", x[1])])],
     "strogatz_shearflow1": [(0, [D(M(u("cos", x[0]), u("cos", x[1])), sn(x[1]))])],
     "strogatz_shearflow2": [(0, [M(u("sq", sn(x[1])), sn(x[0])), M(u("sq", u("cos", x[1])), sn(x[0]))]), (0, [sn(x[0]), M(u("sq", u("cos", x[1])), sn(x[0]))])]}
name, noise, ref, F = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); X, y, Xt, yt, ft, truth, s = S.load(name, noise, 0)
t = time.time(); _, d = U.fit(X, y, "normal", budget=.92 * ref * F); raw = time.time() - t; st, m = d["st"], d["m"]; eq = BS.equation(st, X.shape[1]); model = sp.sympify(eq, locals={f"x{j + 1}": v for j, v in enumerate(s)})
mu = np.asarray(U.pred(st, Xt), float); r2 = float(S.r2(ft, np.nan_to_num(mu, nan=0, posinf=0, neginf=0))); sol = S.solved(truth, model)
TH = {"feynman_II_6_15b": 2., "feynman_I_30_3": .5, "feynman_test_1": .5, "strogatz_bacres1": 2., "strogatz_bacres2": 2., "strogatz_predprey1": 1., "strogatz_predprey2": 1.}  # the true value of the free constants (all equal within a law)
def at_truth(top, R):  # the structure fitted from the true constants (the model's fixed starts may miss them)
    trees = tuple(sorted(map(G.canon, R), key=repr)); lev, v, _ = m.fit(top, trees, np.full(sum(map(G.nth, trees)), TH.get(name, 1.))); return G.State(top, trees, lev, m.lprior(top, trees), v)
m.t_end = G.INF  # the fit's deadline has passed: without this, state scores nothing new
C = [m.state(top, [(G.canon(e), None) for e in R]) for top, R in T[name]]; C2 = [at_truth(top, R) for top, R in T[name]]; tr = max(C + C2, key=lambda q: q.lp); fin = lambda q: bool(np.isfinite(q.lp)); tf = sp.lambdify(s, truth, "numpy")
fitok = fin(tr) and float(np.abs(U.pred(tr, Xt) - ft).max() / np.abs(ft).max())  # the truth structure at its fitted constants against the noiseless test target: small = the structure was entered right
found = bool(sol[1] and r2 > .9999); dv = tr.lp - st.lp if fin(tr) else -G.INF
print(json.dumps(dict(problem=name, noise=noise, ref=ref, secs=round(raw / F, 1), rule=d["noise"], verdict="found" if found else "search" if dv > 0 else "prior" if fin(tr) else "excluded", nats=round(float(dv), 2), d_ev=round(float(tr.lev - st.lev), 2) if fin(tr) else None, d_price=round(float(tr.lpr - st.lpr), 2),
                      lp_answer=round(float(st.lp), 2), lp_truth=round(float(tr.lp), 2), lp_truth_fixed_starts=round(float(max(q.lp for q in C)), 2), lp_truth_from_true_constants=round(float(max(q.lp for q in C2)), 2), truth_key=U.key(tr), truth_fit_err=fitok, K_truth=len(tr.trees), K=len(st.trees), key=U.key(st), model=str(model), truth=str(truth), solved=sol, r2_clean=r2,
                      nonfinite=bool(not np.isfinite(mu).all()), expanded=bool(d["expanded"]), sweeps=d["sweeps"], n_scored=d["n_scored"], rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024), default=lambda o: o.item()), flush=True)
