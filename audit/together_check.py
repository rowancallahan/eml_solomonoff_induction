"""Recount of the test of the three changes together (real-data, notes/together.md) from the raw rows and the data, with own code for the shares, the errors and the "many small effects" evidence.
Every equation is rebuilt from its printed structure (constants refitted, intercept test), since the rows hold no coefficients.  usage: PYTHONPATH=checkout of a331ec8 + main_next.patch : this directory   together_check.py HALF.jsonl NOW.jsonl"""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, multiprocessing, numpy as np
def ridge(X, z):  # own code: z = a + Z b + e, inputs standardised, b ~ N(0, lam s2 I), flat a, 1 / s2; dense covariance and Cholesky, no eigenvalues; averaged over 6 values of lam -> log evidence of z, intercept, coefficients
    from scipy.special import gammaln, logsumexp; n, p = X.shape; m, sd = X.mean(0), X.std(0); Z = (X - m) / sd; r = z - z.mean(); K = Z @ Z.T; l, B = [], []
    for f in (.1, .3, 1, 3, 10, 30):
        lam = min(1., f * (n - 1) / np.trace(K)); C = np.linalg.cholesky(np.eye(n) + lam * K); u = np.linalg.solve(C, r); l.append(gammaln((n - 1) / 2) - (n - 1) / 2 * np.log(np.pi * (u @ u)) - np.log(n) / 2 - np.log(np.diag(C)).sum()); B.append(lam * Z.T @ np.linalg.solve(C.T, u))
    l = np.array(l); b = np.exp(l - logsumexp(l)) @ np.array(B) / sd; return float(logsumexp(l) - np.log(6)), z.mean() - m @ b, b
def starts(trees, X):  # 40 random starts for the free constants, sizes from the spread of the inputs
    import infer as I; k = sum(I.nth(e) for e in trees); rng = np.random.default_rng(0); sd = X.std(); return [rng.standard_normal(k) * rng.choice([.3, 1, 3], k) for _ in range(40)] if k else []
def one(a):
    s, H, N = a; np.seterr(all="ignore"); import family, family_dense, infer as I, bench_unified as U, rand_diag as RD; D = (family if s < 840_000 else family_dense).draw(s); X, y, Xt, ft = D["X"], D["y"], D["Xt"], D["ft"]; err = lambda v: float(np.mean((v - ft) ** 2) / ft.var()); o = dict(seed=s)
    for n, r in (("half", H), ("now", N)):
        m = I.Model(X, y, r["noise"], I.SHARE if n == "half" else I.W0); m.Pf = X; top, t = RD.parse(r["key"]); Z = [m.state(top, [(e, None) for e in t])]; z0 = [m.fit(top, Z[0].trees, th) for th in starts(Z[0].trees, X)]; b = max(z0, key=lambda q: q[0]) if z0 else None
        if b is not None and b[0] > Z[0].lev + 1e-6: Z[0] = I.State(top, Z[0].trees, b[0], m.lprior(top, Z[0].trees), b[1])
        st = m.icept(Z[0]); o[n + "_eq"] = err(U.pred(st, Xt)); o[n + "_gap"] = r["logZ"] - st.lp
        ln = r["dense_noise"] == "lognormal"; q, a0, b = ridge(X, np.log(y) if ln else y); o[n + "_lev"] = q - (np.log(y).sum() if ln else 0) - r["logZ"]; v = a0 + Xt @ b; o[n + "_dense"] = err(np.exp(v) if ln else v)
    return o
if __name__ == "__main__":
    A, B = ({r["seed"]: r for r in map(json.loads, open(f))} for f in sys.argv[1:3]); K = sorted(A); assert K == sorted(B) == [*range(810_000, 810_200), *range(840_000, 840_100)]; assert {r["theta"] for r in A.values()} == {"[0,0.5,1,1]"} and {r["theta"] for r in B.values()} == {"[0,0,1,1]"} and not any(r["log"] for Q in (A, B) for r in Q.values())
    with multiprocessing.Pool(4) as P: C = {o["seed"]: o for o in P.imap_unordered(one, [(s, A[s], B[s]) for s in K])}
    json.dump(C, open(sys.argv[3], "w")); rel = lambda a, b: abs(a - b) / max(abs(b), 1e-6)
    for n, Q in (("half", A), ("now", B)):
        d = [(rel(C[s][n + "_eq"], Q[s]["eq"]), s) for s in K]; e = [(rel(C[s][n + "_dense"], Q[s]["dense"]), s) for s in K]; g = [abs(C[s][n + "_lev"] - Q[s]["nats"]) for s in K]; gap = [C[s][n + "_gap"] for s in K]; print(n, "| equation error agrees within 1e-6:", sum(x < 1e-6 for x, _ in d), "within 1e-3:", sum(x < 1e-3 for x, _ in d), "worst", sorted(d)[-4:], "| dense error", sum(x < 1e-6 for x, _ in e), "| lead in nats, largest difference", max(g), "| logZ - best equation: min %.3f median %.2f max %.2f" % (min(gap), np.median(gap), max(gap)))
    rng = np.random.default_rng(1); b = np.array(K) >= 840_000; z = {n: np.array([Q[s]["nats"] for s in K]) for n, Q in (("half", A), ("now", B))}; ci = lambda v: "%.3f [%.3f, %.3f]" % tuple(np.percentile(v, [50, 10, 90]))
    for t in (0, 5, 10, 20, 30, 50):  # Beta(1/2, 1/2) for each block
        out = []
        for n in ("half", "now"): d, e = (z[n][b] > t).sum(), (z[n][~b] > t).sum(); p, q = rng.beta(d + .5, 100.5 - d, 20000), rng.beta(e + .5, 200.5 - e, 20000); out.append(f"{n} {d} / {e} share {d / 100 / (d / 100 + e / 200):.3f} {ci(p / (p + q))}")
        print("lead >", t, "|", " | ".join(out))
    w = {n: z[n] > 0 for n in z}; print("winner changes: to dense", int((w["half"] & ~w["now"]).sum()), "to equation", int((~w["half"] & w["now"]).sum()), "of these short law", int((~w["half"] & w["now"] & ~b).sum()), "| equation differs", [sum(A[s]["key"] != B[s]["key"] for s, i in zip(K, m) if i) for m in (~b, b)])
    import posterior as PO; cap = lambda v: min(1., v)
    for nm, m in (("short", ~b), ("many", b)):
        Ks = [s for s, i in zip(K, m) if i]; q = {n: np.array([cap(C[s][n + "_eq"]) for s in Ks]) for n in z}; v = {n: np.array([cap(C[s][n + ("_dense" if Q[s]["nats"] > 0 else "_eq")]) for s in Ks]) for n, Q in (("half", A), ("now", B))}
        for l, u in (("equation", q), ("winner", v)): d = u["now"] - u["half"]; print(nm, l, f"{u['now'].mean():.4f} -> {u['half'].mean():.4f} | flat 95%% %.4f [%.4f, %.4f]" % tuple(np.percentile(PO.error(d), [50, 2.5, 97.5])), "| better, worse by > .01:", (d > .01).sum(), (d < -.01).sum())
        x = q["half"] - v["half"]; print(nm, "at w = 1/2, winner against equation always: gain", "%.4f [%.4f, %.4f]" % tuple(np.percentile(PO.error(x), [50, 2.5, 97.5])))
