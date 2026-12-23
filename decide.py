"""python decide.py SEED ..  (GA as in loss.py; BUDGET = wall seconds per fit; OUT = directory for the scored states): one JSON row per family set.  Prior, posterior and search are those of a331ec8; only the answer differs.
map: the reported equation.  avg: posterior mean prediction over the scored finite states (400 best); no equation.  near: the scored state closest to avg on the training inputs.
proj: projection predictive selection (Piironen, Vehtari).  Terms = the roots of those states with their constants; forward selection of the term that brings least squares ON avg closest to avg, at the training inputs.
  SIZE, fixed before any result: the smallest one with |avg - proj|^2 <= EXCESS x V, V = posterior variance of the mean function (between states + sigma^2 (K + 1) / N within) averaged over the training inputs.
  The posterior expected squared error of an equation is V + |avg - equation|^2, so the equation costs at most EXCESS = 10% more than the best possible prediction.
_K = summands of the multiplied-out equation (its length), _roots = roots of the state or chosen terms."""
import os, sys, json, pickle, loss as L, numpy as np, sympy as sp, bench_unified as U, mild_drive as MD; from scipy.special import logsumexp; from multiprocessing import Pool
EXCESS = .1
def project(C, w, m, Z, Zt):  # -> terms (state-root columns), coefficients, prediction at Zt
    P = np.array([U.pred(c, Z) for c in C]); a = w @ P; V = float(w @ [((q - a) ** 2).mean() + ((m.y - q) ** 2).sum() / (m.N - 1 - len(c.trees)) * (len(c.trees) + 1) / m.N for q, c in zip(P, C)]); B = {}
    for c in C:
        for e, th in c.items() if not c.top else [(c, None)]:
            g = (lambda X, c=c: U.pred(c, X)) if c.top else (lambda X, e=e, th=th: L.model.ev(e, X, iter(th))); k = id(c) if c.top else (e, tuple(float(f"{t:.3g}") for t in th))
            if k not in B: B[k] = (g, e, th)
    B = list(B.values()); A = np.array([g(Z) for g, _, _ in B]).reshape(len(B), m.N); S, Q, r = [], [np.ones(m.N) / np.sqrt(m.N)], a - a.mean()
    while (r ** 2).mean() > EXCESS * V:
        q = np.array(Q).T; R = A - (A @ q) @ q.T; n = (R ** 2).sum(1); g = np.where(n > 1e-8 * (A ** 2).sum(1), (R @ r) ** 2 / np.maximum(n, 1e-300), -1.); i = int(np.argmax(g)); assert g[i] > 0 and i not in S; S.append(i); u = R[i] / np.sqrt(n[i]); u = u - q @ (q.T @ u); u /= np.linalg.norm(u); Q.append(u); r = r - (r @ u) * u
    b = np.linalg.lstsq(np.c_[np.ones(m.N), A[S].T], a, rcond=None)[0]; return [B[i][1:] for i in S], b, np.c_[np.ones(len(Zt)), np.array([B[i][0](Zt) for i in S]).reshape(len(S), len(Zt)).T] @ b
def text(terms, b, p):  # the printed equation
    xs = sp.symbols(f"x1:{p + 1}", real=True); f = lambda v: sp.Float(float(v), 17); st = lambda c: sp.exp(f(c.v[0]) + sum(f(q) * MD.sym(e, xs, iter(th)) for q, (e, th) in zip(c.v[1:], c.items())))
    return str(f(b[0]) + sum(f(q) * (st(e) if th is None else MD.sym(e, xs, iter(th))) for q, (e, th) in zip(b[1:], terms)))
def eq(c, p, X):  # the state's equation; the printed one must give the model's own predictions on X
    e = text([(c, None)], [0, 1], p) if c.top else text(c.items(), c.v[:1 + len(c.trees)], p); xs = sp.symbols(f"x1:{p + 1}", real=True); g = sp.sympify(e, locals={x.name: x for x in xs}); J = [j for j, x in enumerate(xs) if x in g.free_symbols]
    q, mu = np.broadcast_to(sp.lambdify([xs[j] for j in J], g, "numpy")(*X[:, J].T), len(X)), U.pred(c, X); assert np.allclose(q, mu, rtol=1e-6, atol=1e-6 * np.abs(mu).max()), ("printed equation is not the model's", e); return e
def one(s):
    D = L.F.draw(s); M = D["meta"]; f, p, T = D["ft"], M["p"], M["terms"]; r = U.fit(D["X"], D["y"], "normal", budget=float(os.environ["BUDGET"]), seed=s, max_gb=8)[1]; st, m = r["st"], r["m"]
    C = sorted(m.finite(), key=lambda c: -c.lp)[:400]; w = np.array([c.lp for c in C]); w = np.exp(w - logsumexp(w)); Pt, Px = (np.array([U.pred(c, Z) for c in C]) for Z in (D["Xt"], D["X"])); near = C[int(np.argmin(((Px - w @ Px) ** 2).mean(1)))]
    ok = np.isfinite(Pt)  # at every point the average is over the states finite there
    pickle.dump(dict(seed=s, noise=m.noise, states=[(c.top, c.trees, c.lev, c.lpr, c.v) for c in C], Pt=Pt.astype(np.float32), Px=Px), open(f"{os.environ['OUT']}/{s}.pkl", "wb"))
    pt, b, mu = project(C, w, m, D["X"], D["Xt"]); same = m.noise == "normal"; a, q = (L.score(L.infer.Model(D["X"], D["y"]), D, t) for t in (T, [t for t in T if t["seen"]]))
    o = dict(seed=s, cell=M["cell"], p=p, N=M["N"], k=M["k"], m=M["m"], noise=M["noise"], model=m.noise, secs=r["secs"], det=sum(t["seen"] for t in T), avg=min(1., float(np.mean((w @ np.where(ok, Pt, 0) / (w @ ok) - f) ** 2) / f.var())), o_true=a[1], o_seen=q[1], lp=st.lp, d_true=a[0] - st.lp if same else None, d_seen=q[0] - st.lp if same else None, w0=float(w[0]))
    for n, e, K in (("map", eq(st, p, D["X"]), len(st.trees)), ("near", eq(near, p, D["X"]), len(near.trees)), ("proj", text(pt, b, p), sum(len(e.trees) if th is None else 1 for e, th in pt))):
        g = L.FG.grade(e, D); o |= {n: g["mse_in"], n + "_ae": g["mae_in"], n + "_roots": K, n + "_K": sum(bool(t.free_symbols) for t in L.FG.summands(sp.sympify(e, locals={f"x{j + 1}": sp.Symbol(f"x{j + 1}", real=True) for j in range(p)}))), n + "_right": g["right"], n + "_vars": g["variables"], n + "_found": g["found"], n + "_false": g["false"], n + "_eq": e if len(e) < 2000 else e[:2000] + " .."}
    assert abs(o["proj"] - min(1., float(np.mean((mu - f) ** 2) / f.var()))) < 1e-6; return o
if __name__ == "__main__":
    with Pool(int(os.environ.get("NP", 4))) as P: [print(json.dumps(r, default=float), flush=True) for r in P.imap_unordered(one, map(int, sys.argv[1:]), chunksize=1)]
