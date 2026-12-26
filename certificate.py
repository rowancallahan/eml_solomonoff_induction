"""Can one step improve the equation?  best_step(m, st) looks at every deletion of a root, every addition and every swap over the library
  x_j, u(x_j) for the unary functions, x_i * x_j, x_i / x_j   (all p inputs; no free constants, finite on the box)
and returns the best neighbour by EXACT score and how much it gains (nats).  Gain <= 0: a certificate that the equation is a local optimum.
Linear output without free constants: every neighbour is scored exactly by a rank-1 update, prices without pointers.  Otherwise (exp output, free constants, shared parts) the update only ranks the neighbours and the 40 best are scored exactly: a gain found is real, none found is not a proof."""
import os, sys, time, numpy as np, model as M; from math import lgamma, log
LN2 = np.log(2)
def library(m):  # yields (column block, price in bits, block -> tree)
    X, p = m.X, m.p; lo, hi = X.min(0), X.max(0); b = lambda e: M.bits([e], p, m.w, m.P)
    yield X.T, b(("x", 0)), lambda i: ("x", int(i))
    for u in M.U:
        J = np.array([j for j in range(p) if M.box((u, ("x", j)), lo, hi, None) is not None and u != "neg"], int)
        if len(J): yield M.U[u](X[:, J]).T, b((u, ("x", 0))), lambda i, u=u, J=J: (u, ("x", int(J[i])))
    ok = np.flatnonzero((lo > 0) | (hi < 0))
    for i in range(p):
        if i: yield (X[:, :i] * X[:, i:i + 1]).T, b(("mul", ("x", 0), ("x", 1))), lambda k, i=i: M.canon(("mul", ("x", int(k)), ("x", i)))
        J = ok[ok != i]
        if len(J): yield (X[:, i:i + 1] / X[:, J]).T, b(("div", ("x", 0), ("x", 1))), lambda k, i=i, J=J: ("div", ("x", i), ("x", int(J[k])))
def best_step(m, st, keep=40):
    t, K = st.top, len(st.trees); eta = m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]; w, z = m.work(t, (np.exp(eta) if t else eta) if (m.noise, t) not in (("normal", 0), ("lognormal", 1)) else None); sw = np.sqrt(w); o = sw / np.linalg.norm(sw); cen = lambda F: (F * sw) - np.outer((F * sw) @ o, o); y = cen(z[None])[0]; zz = y @ y
    F = cen(m.design(st.trees, st.v[1 + K:])[:, 1:].T); nth = [M.nth(e) for e in st.trees]; n0 = sum(nth); price = [M.bits([e], m.p, m.w, m.P) for e in st.trees]; tot = sum(price); r = m.P.root
    ev = lambda R, d: (m.N - 1 - d) / 2 * np.log1p(m.N) - (m.N - 1) / 2 * np.log1p(m.N * np.maximum(1 - R / zz, 1e-15)); pr = lambda k, b: lgamma(k + 1) - LN2 * (k * r + b); C = []
    q, L = np.linalg.qr(F.T) if K else (np.zeros((m.N, 0)), np.zeros((0, 0))); Li = np.linalg.inv(L); ai = (Li ** 2).sum(1); b = Li @ (q.T @ y); e = y - q @ (q.T @ y); R = zz - e @ e; A = 1 / ai  # b: coefficients, ai: diagonal of the inverse Gram matrix
    down = np.array([ev(R - b[k] ** 2 * A[k], K - 1 + n0 - nth[k]) + pr(K - 1, tot - price[k]) for k in range(K)]); C = [(float(v), k, None) for k, v in enumerate(down)]; at = [K + n0 - n for n in nth]
    for V, c0, tree in library(m):
        V = cen(V); n2 = (V * V).sum(1); G = V @ q; d = n2 - (G * G).sum(1); bad = d <= 1e-9 * n2; d[bad] = 1.; c = V @ e; U = G @ Li.T; U2 = U * U / d[:, None]  # one projection gives the addition and all K swaps
        s = np.empty((len(V), K + 1)); s[:, K] = ev(R + c * c / d, K + 1 + n0) + pr(K + 1, tot + c0)
        if K: s[:, :K] = ev(R + (c * c / d)[:, None] - (b - U * (c / d)[:, None]) ** 2 / (ai + U2), np.array(at)) + lgamma(K + 1) - LN2 * (K * r + tot + c0 - np.array(price))
        s[bad] = -np.inf; f = s.ravel()
        for i in np.argpartition(-f, min(keep, f.size) - 1)[:keep]: C.append((float(f[i]), None if i % (K + 1) == K else int(i % (K + 1)), tree(i // (K + 1))))
        C = sorted(C, key=lambda c: -c[0])[:keep]
    best = None
    for s, k, e in C:
        T = [x for j, x in enumerate(st.trees) if j != k] + [e] * (e is not None)
        if e in st.trees or not np.isfinite(s): continue
        x = m.score(t, T)
        if np.isfinite(x.lp) and (best is None or x.lp > best.lp) and all(M.finite(a, m.X.min(0), m.X.max(0), iter(th)) for a, th in x.items()): best = x
    return best, best.lp - st.lp if best else -np.inf
if __name__ == "__main__":  # python certificate.py OPEN RULES OUT k/n: the reported equations (before the intercept test) of rules_run.py
    import glob, json, pickle; k, n = map(int, sys.argv[4].split("/")); Z = {int(q[:-2]): f for f in sorted(glob.glob(sys.argv[1] + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; o = open(f"{sys.argv[3]}_{k}.jsonl", "w")
    for f in sorted(glob.glob(sys.argv[2] + "/*.pkl"))[k::n]:
        s = int(os.path.basename(f)[:-4]); R = pickle.load(open(f, "rb")); z = np.load(Z[s]); w = max(R, key=lambda q: R[q]["logZ"]); m = M.Model(z[f"{s}_X"], z[f"{s}_y"], w); st = M.State(*R[w]["st0"]); t = time.time(); b, g = best_step(m, st)
        print(json.dumps(dict(seed=s, N=m.N, p=m.p, K=len(st.trees), exact=not st.top and not any(map(M.nth, st.trees)), gain=float(g), secs=round(time.time() - t, 2), run=sum(q["secs"] for q in R.values()), now=repr((st.top, st.trees)), better=repr((b.top, b.trees)) if b else None)), file=o, flush=True)
