"""Joint MAP of (subset, dense term on / off), scales summed out, on the linear cells where the reporting rules differ. usage: python shape_dense_check.py"""
import shape_bench as SB, linear as L, numpy as np
def go(j):
    c, k = j; X, y, _, Xt, ft, T, _ = SB.data("linear10", c, k); f = L.fit(X, y, seed=k % 1000); m = f["m"]; med = np.median(y); mse = lambda mu: ((mu - ft) ** 2).mean() / ((med - ft) ** 2).mean()
    st = [(L.logsumexp(g) if len(g) else -np.inf, d, S, g) for S, q in m.seen.items() for d, g in ((0, q[:1]), (1, q[1:]))]; lp, d, S, g = max(st, key=lambda t: t[0]); S = list(S); w = np.exp(g - lp)
    b = sum(w[i, t] * m.coef((i + d, t), S) for i in range(len(g)) for t in range(w.shape[1])) / m.sd; alt = max(t[0] for t in st if t[1] != d); h = f["h"]
    return f"{c}: joint MAP {'dense' if d else 'sparse'} + {len(S)} terms, {lp - alt:.1f} nats above the best {'sparse' if d else 'dense'} state, mse {mse(m.ym + (Xt - m.mu) @ b):.4f} | P(dense) {f['dense']:.2f}, posterior mean mse {mse(f['a'] + Xt @ f['beta']):.4f}, single-scale MAP lam index {h[0]} k {len(f['S'])}, gap {f['gap']:.3f}"
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(2) as P: [print(r, flush=True) for r in P.imap(go, [j for j in SB.runs("linear10") if any(s in j[0] for s in ("s20", "s40", "s100", "dup", "n50_p1000"))])]
