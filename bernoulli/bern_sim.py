"""Simulated yes / no data: sparse logistic laws.   usage: python bern_sim.py run DIR OUT.jsonl | report OUT.jsonl   (DIR: 9db21775 + bernoulli.patch)
Sets 0-19 linear, 20-39 one curved term, 40-59 one product (each with 1 to 3 plain inputs beside; linear: 1 to 4), 60-79 more linear, 80-89 no signal; 1000 + these: other draws, to try the script.  200 / 500 / 1,000 rows, 5 / 10 / 20 inputs, every term with a standard deviation of 1 to 2 on the logit; 60 s per fit, one thread
Arms: bernoulli | normal: today's version on 0 / 1, prediction cut to .01 .. .99 | lasso_x, lasso_lib: logistic lasso, penalty by 5-fold log loss, on the inputs / on inputs, unary terms and products; _1se: the largest penalty within one standard error
right: the terms span the true logit exactly (constants refitted to it), none is superfluous; lasso: the chosen terms are the true ones"""
import os, sys, json, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np; from multiprocessing import get_context
def draw(k, M):  # -> X, y, new X, new y, true logits of both, true trees
    r = np.random.default_rng([20261226, k]); k %= 1000; kind = "null" if k >= 80 else "linear" if k < 20 or k >= 60 else "curved" if k < 40 else "product"; N, p = int(r.choice([200, 500, 1000])), int(r.choice([5, 10, 20])); pos = kind == "curved" and r.random() < .5; X = r.uniform(*((.2, 4) if pos else (-2, 2)), (N + 4000, p)); J = r.permutation(p); x = lambda j: ("x", int(j))
    T = [] if kind == "null" else [x(j) for j in J[:r.integers(1, 5 if kind == "linear" else 4)]]; T += [(str(r.choice(["inv", "ln", "sq"] if pos else ["sq", "exp", "sin"])), x(J[-1]))] if kind == "curved" else [M.canon(("mul", x(J[-1]), x(J[-2])))] if kind == "product" else []
    e = np.full(len(X), r.uniform(-1, 1)); [e.__iadd__(r.choice([-1, 1]) * r.uniform(1, 2) * (f - f[:N].mean()) / f[:N].std()) for f in (M.ev(t, X, None) for t in T)]; y = (r.random(len(X)) < 1 / (1 + np.exp(-e))) * 1.; assert 0 < y[:N].mean() < 1; return kind, X[:N], y[:N], X[N:], y[N:], e[:N], e[N:], tuple(sorted(T, key=repr))
def loss(q, y): q = np.clip(q, 1e-12, 1 - 1e-12); return dict(log=float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()), brier=float(((q - y) ** 2).mean()))
def job(a):
    k, d = a; warnings.filterwarnings("ignore"); np.seterr(all="ignore"); sys.path.insert(0, d); os.chdir(d); import model as M, bench_unified as U; from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import StratifiedKFold
    kind, X, y, Z, z, e, ez, T = draw(k, M); R = []; row = lambda arm, q, terms, right, t, **kw: R.append(dict(set=k, kind=kind, N=len(y), p=X.shape[1], arm=arm, right=bool(right), terms=[M.show(c) for c in terms], truth=[M.show(c) for c in T], secs=time.time() - t, **loss(q, z), oracle=loss(1 / (1 + np.exp(-ez)), z)["log"], **kw))
    def right(st):
        if st.top or not st.trees or not T: return not st.trees and not T
        m = M.Model(X, e); K = len(st.trees); _, v, _ = m.fit(0, st.trees, st.v[1 + K:], tol=1e-15)
        if v is None: return False
        F = m.design(st.trees, v[1 + K:]); return np.abs(F @ v[:1 + K] - e).max() < 1e-5 * np.abs(e).max() and (np.abs(v[1:1 + K]) * F[:, 1:].std(0) > 1e-5).all()
    for n in ("bernoulli", "normal"):
        t = time.time(); r = U.fit(X, y, n, budget=60.)[1]; st = r["st"]; q = U.prob(st, Z) if n == "bernoulli" else np.clip(np.nan_to_num(U.pred(st, Z), nan=y.mean()), .01, .99); row(n, q, st.trees, right(st), t, says=r["say"].splitlines()[0], lp=float(st.lp), truth_lp=float(M.Model(X, y, n).score(0, T).lp))
    x = [("x", j) for j in range(X.shape[1])]; lib = x + [(u, c) for u in M.U if u != "neg" for c in x] + [M.canon(("mul", c, f)) for i, c in enumerate(x) for f in x[:i]]
    for n, E in (("lasso_x", x), ("lasso_lib", lib)):
        t = time.time(); A, B = (np.array([M.ev(c, W, None) for c in E]).T for W in (X, Z)); g = np.isfinite(A).all(0) & (np.abs(A).max(0) < 1e6); A, B, E = A[:, g], B[:, g], [c for c, o in zip(E, g) if o]; m, s = A.mean(0), A.std(0); A, B = (A - m) / s, np.clip(np.nan_to_num((B - m) / s), -20, 20)
        C = np.geomspace(1, 1e-3, 25) ** -1 * 1 / np.abs(A.T @ (y - y.mean())).max() * 1.001; fit = lambda c, i: LogisticRegression(l1_ratio=1, solver="liblinear", C=c, intercept_scaling=100, max_iter=300, random_state=0).fit(A[i], y[i]); L = np.array([[loss(fit(c, tr).predict_proba(A[te])[:, 1], y[te])["log"] for c in C] for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(A, y)]); mu, se = L.mean(0), L.std(0, ddof=1) / 5 ** .5; b = int(np.argmin(mu))
        for tag, i in (("", b), ("_1se", int(np.argmax(mu <= mu[b] + se[b])))): f = fit(C[i], slice(None)); S = [c for c, w in zip(E, f.coef_[0]) if abs(w) > 1e-6]; row(n + tag, f.predict_proba(B)[:, 1], S, set(S) == set(T), t)
    print(k, kind, f"{sum(q['secs'] for q in R[:2]):.0f} s", flush=True); return R
def report(f):
    R = [json.loads(l) for l in open(f)]; A = list(dict.fromkeys(r["arm"] for r in R)); assert len({r["set"] for r in R}) == 90; G = {(r["set"], r["arm"]): r for r in R}; I = lambda *k: [s for s in range(90) if G[s, A[0]]["kind"] in k and (s < 60 or k != ("linear",))]; mean = lambda K, a, q: np.mean([G[s, a][q] for s in K]); curved = lambda r: any(t[0] != "x" for t in r["terms"])
    print("| sets | n | " + " | ".join(A) + " | true law |\n|" + "---|" * (len(A) + 3))
    for t, K in (("linear", I("linear")), ("curved", I("curved")), ("product", I("product")), ("all 60", list(range(60)))): print(f"| {t}: right terms | {len(K)} | " + " | ".join(str(sum(G[s, a]["right"] for s in K)) for a in A) + f" | |\n| {t}: log loss | | " + " | ".join(f"{mean(K, a, 'log'):.4f}" for a in A) + f" | {mean(K, A[0], 'oracle'):.4f} |\n| {t}: Brier | | " + " | ".join(f"{mean(K, a, 'brier'):.4f}" for a in A) + " | |")
    lin, null = [s for s in range(90) if G[s, A[0]]["kind"] == "linear"], list(range(80, 90)); print(f"| a curved term or product on {len(lin)} linear sets | | " + " | ".join(str(sum(curved(G[s, a]) for s in lin)) for a in A) + " | |\n| any term without signal | 10 | " + " | ".join(str(sum(bool(G[s, a]["terms"]) for s in null)) for a in A) + " | |\n| seconds, median | | " + " | ".join(f"{np.median([G[s, a]['secs'] for s in range(90)]):.1f}" for a in A) + " | |")
    n = {a: sum(G[s, a]["right"] for s in range(60)) for a in A}; ab = lambda w: f"{'met' if w else 'FAILED'}"; best = min((a for a in A if "lasso" in a), key=lambda a: mean(range(60), a, "log")); d = mean(range(20), "bernoulli", "log") - min(mean(range(20), a, "log") for a in A if "lasso" in a); D = [G[s, "bernoulli"]["log"] - G[s, best]["log"] for s in range(20, 60)]; fc = sum(curved(G[s, "bernoulli"]) for s in lin)
    print(f"\nMARK 3a right terms, more than today's normal noise and than every lasso: {ab(n['bernoulli'] > max(v for a, v in n.items() if a != 'bernoulli'))} {n}\nMARK 3b log loss on the 40 curved and product sets below the best lasso ({best}): {ab(np.mean(D) < 0)} {np.mean(D):+.4f}, better in {sum(q < 0 for q in D)} of 40\nMARK 3c linear sets, log loss at most .005 above the best lasso: {ab(d <= .005)} {d:+.4f}\nMARK 4 false curved terms on linear sets, at most 2 of {len(lin)}: {ab(fc <= 2)} {fc}")
    M_ = [G[s, "bernoulli"] for s in range(60) if not G[s, "bernoulli"]["right"]]; print("\nmisses:", len(M_), "| the truth scores higher (search missed it):", sum(r["truth_lp"] > r["lp"] + .01 for r in M_)); [print(f"- set {r['set']}, N {r['N']}, p {r['p']}: truth {' + '.join(r['truth'])} | found {' + '.join(r['terms'])} | lead {r['lp'] - r['truth_lp']:+.1f} nats") for r in M_]
if __name__ == "__main__":
    if sys.argv[1] == "report": report(sys.argv[2]); sys.exit()
    d, f = map(os.path.abspath, sys.argv[2:4]); done = {json.loads(l)["set"] for l in open(f)} if os.path.exists(f) else set(); K = [k for k in (map(int, sys.argv[4:]) if len(sys.argv) > 4 else range(90)) if k not in done]
    with get_context("spawn").Pool(4, maxtasksperchild=1) as P, open(f, "a") as o:
        for R in P.imap_unordered(job, [(k, d) for k in K], chunksize=1): [o.write(json.dumps(r) + "\n") for r in R]; o.flush()
