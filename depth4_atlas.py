"""Depth-4 atlas: what pure-EML trees of depth <= 4 (and sums of them) can represent exactly / approximately.
Tree of depth d = eml(A, B) with A, B in S_{d-1} (all trees of depth <= d-1 over the leaves), so
T_ij = exp(A_i) - ln(B_j) is a DIFFERENCE of two row vectors. Every inner product with T_ij separates:
<T_ij, r> = <eA_i, r> - <lB_j, r>, |T_ij|^2 = |eA_i|^2 + |lB_j|^2 - 2 <eA_i, lB_j>; so scoring all
(#S_{d-1})^2 depth-d trees against a residual = one GEMM (eA x lB^T) + elementwise work. This makes EXACT
enumeration of all 467M two-variable depth-4 trees cheap (no tree is ever materialized).
Real-valued trees only: exp(A_i) and ln(B_j) both real and finite on the grid, |exp(A_i)| <= 1e100 (complex128,
principal log, as eml_svi.py; subtrees inside A, B may be complex). Fit: y ~ a + sum_k b_k T_k by least squares.
usage: python depth4_atlas.py [1|2]   (1 = one variable on [0.2, 2], 2 = two variables on [0.5, 3]^2)"""
import sys, json, time, numpy as np, mpmath as mp, sympy as sp
mp.mp.dps = 50
CAP, EXACT = 1e100, 1e-25
T1 = {"x": lambda m, x: x, "x^2": lambda m, x: x ** 2, "x^3": lambda m, x: x ** 3, "sqrt(x)": lambda m, x: m.sqrt(x),
      "1/x": lambda m, x: 1 / x, "1/x^2": lambda m, x: 1 / x ** 2, "exp(x)": lambda m, x: m.exp(x),
      "exp(-x)": lambda m, x: m.exp(-x), "ln(x)": lambda m, x: m.log(x), "x*ln(x)": lambda m, x: x * m.log(x),
      "sin(x)": lambda m, x: m.sin(x), "cos(x)": lambda m, x: m.cos(x), "exp(-x^2)": lambda m, x: m.exp(-x ** 2),
      "logistic": lambda m, x: 1 / (1 + m.exp(-x)), "tanh(x)": lambda m, x: m.tanh(x), "|x|": lambda m, x: abs(x),
      "x/(1+x)": lambda m, x: x / (1 + x)}
T2 = {"x+y": lambda m, x, y: x + y, "x-y": lambda m, x, y: x - y, "x*y": lambda m, x, y: x * y,
      "x/y": lambda m, x, y: x / y, "x/y^2": lambda m, x, y: x / y ** 2, "x^2+y^2": lambda m, x, y: x ** 2 + y ** 2,
      "sqrt(x^2+y^2)": lambda m, x, y: m.sqrt(x ** 2 + y ** 2), "exp(-x*y)": lambda m, x, y: m.exp(-x * y)}

def ceml(l, r):
    with np.errstate(all="ignore"):
        return np.exp(np.clip(l.real, -300, 300) + 1j * l.imag) - np.log(r)

def ev(rpn, leaves, m=None):  # RPN key (paper format, E = eml); m=None -> numpy complex128, m=mp -> mpmath
    st = []
    for c in rpn:
        if c != "E": st.append(leaves[c])
        else:
            b, a = st.pop(), st.pop()
            st.append(ceml(a, b) if m is None else (mp.exp(a) - mp.log(b) if b != 0 else mp.inf))
    return st[0]

def levels(leaves, D):
    """S_k = leaves + all eml(a, b), a, b in S_{k-1}  (= every tree of depth <= k). Values and RPN keys."""
    names = list(leaves); V = np.stack([leaves[c] + 0j for c in names]); R = names[:]; S = [(V, R)]
    for k in range(1, D):
        V = np.concatenate([S[0][0], ceml(V[:, None], V[None]).reshape(-1, V.shape[1])])
        R = names + [a + b + "E" for a in R for b in R]; S.append((V, R))
    return S

def pairs(V, R):
    """Depth-(k+1) trees over slot set S_k: real-valid rows of exp(S_k) and ln(S_k)."""
    with np.errstate(all="ignore"):
        A, L = np.exp(np.clip(V.real, -300, 300) + 1j * V.imag), np.log(V)
        okA = np.isfinite(A).all(1) & (np.abs(A.imag) <= 1e-12 * (1 + np.abs(A.real))).all(1) & (np.abs(A.real) <= CAP).all(1)
        okL = np.isfinite(L).all(1) & (np.abs(L.imag) <= 1e-12).all(1)
    return dict(A=A.real[okA], L=L.real[okL], ra=[R[i] for i in np.flatnonzero(okA)], rl=[R[i] for i in np.flatnonzero(okL)])

def scan(P, Q, Rs, top=48, cb=None):
    """Best trees T_ij to add to basis Q (N x m orthonormal) for each residual column of Rs (N x t, Rs _|_ Q):
    score = <T, r>^2 / |P_perp T|^2 (= drop in RSS). Returns per column top (i, j)."""
    Ap, Lp = P["A"] - P["A"] @ Q @ Q.T, P["L"] - P["L"] @ Q @ Q.T
    nA, nL, ra, rl = (Ap ** 2).sum(1), (Lp ** 2).sum(1), Ap @ Rs, Lp @ Rs
    cb = cb or max(1, int(4e6 // len(Lp))); best = [(np.zeros(0), np.zeros(0, int)) for _ in range(Rs.shape[1])]
    for c in range(0, len(Ap), cb):
        G = Ap[c:c + cb] @ Lp.T; tot = nA[c:c + cb, None] + nL[None]; den = tot - 2 * G
        ok = den > 1e-9 * tot + 1e-300
        for t in range(Rs.shape[1]):
            s = np.where(ok, (ra[c:c + cb, None, t] - rl[None, :, t]) ** 2 / np.where(ok, den, 1), -1).ravel()
            k = np.argpartition(-s, min(top, len(s) - 1))[:top]
            sc, ix = np.r_[best[t][0], s[k]], np.r_[best[t][1], k + c * len(Lp)]
            o = np.argsort(-sc)[:top]; best[t] = (sc[o], ix[o])
    return [[divmod(int(i), len(Lp)) for i in ix] for _, ix in best]

def basis(N, vecs):
    Q, _ = np.linalg.qr(np.stack([np.ones(N)] + list(vecs), 1)); return Q

def add_best(P, sel, y):
    """Greedy step: refit every top candidate exactly, keep the lowest RSS (ties < 1e-9 -> shortest RPN)."""
    Q = basis(len(y), [v for _, v in sel]); r = y - Q @ (Q.T @ y); c = []
    for i, j in scan(P, Q, r[:, None])[0]:
        T = P["A"][i] - P["L"][j]; tp = T - Q @ (Q.T @ T)
        rel = np.linalg.norm(r - (tp @ r) / (tp @ tp) * tp) / np.linalg.norm(y - y.mean())
        c.append((max(rel, 1e-9), len(P["ra"][i] + P["rl"][j]), P["ra"][i] + P["rl"][j] + "E", T))
    c.sort(key=lambda z: z[:2]); return sel + [(c[0][2], c[0][3])]

def rel_err(sel, y):
    Q = basis(len(y), [v for _, v in sel]); r = y - Q @ (Q.T @ y); return float(np.linalg.norm(r) / np.linalg.norm(y - y.mean()))

def weights(Ts, v):  # a, b_1..b_K on standardized columns (trees can be ~1e6 + small variation)
    T = np.stack(Ts, 1); m, s = T.mean(0), T.std(0); w = np.linalg.lstsq(np.c_[np.ones(len(v)), (T - m) / s], v, rcond=None)[0]
    return [float(w[0] - (w[1:] * m / s).sum())] + list(map(float, w[1:] / s))

def best_pair_exhaustive(P, ys):
    """Exact best 2-tree subset over the (deduplicated) explicit depth-<=d library, all targets at once."""
    T = (P["A"][:, None] - P["L"][None]).reshape(-1, P["A"].shape[1])
    rp = [a + b + "E" for a in P["ra"] for b in P["rl"]]
    U = T - T.mean(1, keepdims=True); nrm = np.linalg.norm(U, axis=1); keep = nrm > 1e-9 * (1 + np.abs(T).max(1))
    U = U[keep] / nrm[keep, None]; U *= np.sign(U[:, :1] + 1e-300)
    _, first = np.unique(np.round(U, 9), axis=0, return_index=True)
    order = sorted(first, key=lambda i: len(rp[np.flatnonzero(keep)[i]])); idx = np.flatnonzero(keep)[order]; U = U[order]
    Y = ys - ys.mean(0); Y /= np.linalg.norm(Y, axis=0); g = U @ Y; best = [(-1, 0, 0)] * Y.shape[1]
    for c in range(0, len(U), 256):
        C = U[c:c + 256] @ U.T; dn = 1 - C ** 2; ok = dn > 1e-10
        for t in range(Y.shape[1]):
            s = np.where(ok, (g[c:c + 256, None, t] ** 2 + g[None, :, t] ** 2 - 2 * C * g[c:c + 256, None, t] * g[None, :, t])
                         / np.where(ok, dn, 1), -1)
            k = np.unravel_index(np.argmax(s), s.shape)
            if s[k] > best[t][0] + 1e-12: best[t] = (s[k], c + k[0], k[1])
    return [[(rp[idx[i]], T[idx[i]]), (rp[idx[j]], T[idx[j]])] for _, i, j in best], len(U)

def mp_check(rpn, f, pts, var):
    """50-digit least-squares affine fit of the tree to f on pts; relative RMS and max error (scaled by sd f)."""
    with mp.workdps(50):
        T = [ev(rpn, dict(zip("1" + var, (mp.mpf(1),) + p)), mp) for p in pts]; F = [f(mp, *p) for p in pts]
        if any(abs(mp.im(t)) > mp.mpf(10) ** -40 or not mp.isfinite(t) for t in T): return None
        T = [mp.re(t) for t in T]; n = len(T); mt, mf = sum(T) / n, sum(F) / n
        b = sum((t - mt) * (v - mf) for t, v in zip(T, F)) / sum((t - mt) ** 2 for t in T); a = mf - b * mt
        res = [v - a - b * t for t, v in zip(T, F)]; sd = mp.sqrt(sum((v - mf) ** 2 for v in F) / n)
        return dict(a=mp.nstr(a, 20), b=mp.nstr(b, 20), rel_rms_mp=float(mp.sqrt(sum(r ** 2 for r in res) / n) / sd),
                    rel_max_mp=float(max(abs(r) for r in res) / sd))

def formula(rpn, var):
    S = {c: sp.Symbol(c, positive=True) for c in var}; S["1"] = sp.Integer(1); st = []
    for c in rpn:
        if c != "E": st.append(S[c])
        else: b, a = st.pop(), st.pop(); st.append(sp.exp(a) - sp.log(b))
    return str(sp.simplify(st[0])) if len(rpn) <= 15 else str(sp.powsimp(sp.expand_log(st[0], force=False)))

def main(nv):
    TG, var = (T1, "x") if nv == 1 else (T2, "xy")
    if nv == 1: X = [np.linspace(0.2, 2, 200)]; pts = [(mp.mpf(1) / 5 + mp.mpf(9) / 5 * i / 399,) for i in range(400)]
    else:
        g = np.linspace(0.5, 3, 12); X = [a.ravel() for a in np.meshgrid(g, g)]
        pts = [(mp.mpf(1) / 2 + mp.mpf(5) / 2 * i / 29, mp.mpf(1) / 2 + mp.mpf(5) / 2 * j / 29) for i in range(30) for j in range(30)]
    leaves = dict(zip("1" + var, [np.ones_like(X[0])] + X)); N = len(X[0])
    S = levels(leaves, 4); Ps = {d: pairs(*S[d - 1]) for d in range(1, 5)}
    cnt = {d: len(S[d - 1][1]) ** 2 for d in range(1, 5)}
    print(json.dumps(dict(nvar=nv, slots=[len(s[1]) for s in S], trees_by_depth=cnt,
                          real_valid_pairs={d: len(P["ra"]) * len(P["rl"]) for d, P in Ps.items()})), flush=True)
    y = {k: f(np, *X) for k, f in TG.items()}
    # log link: log y = a + sum b_k T_k (positive targets only)
    jobs = [(k, "id", y[k]) for k in TG] + [(k, "log", np.log(y[k])) for k in TG if (y[k] > 0).all() and k != "|x|"]
    out1, outw = open(f"results/atlas_single_{nv}v.jsonl", "w"), open(f"results/atlas_width_{nv}v.jsonl", "w")
    prev = {}
    for d in range(1, 5):  # single best tree per target at each depth (exact enumeration, all targets in one scan)
        t0 = time.time(); Y = np.stack([y[k] - y[k].mean() for k in TG], 1); Q = basis(N, [])
        tops = scan(Ps[d], Q, Y)
        for (k, f), top in zip(TG.items(), tops):
            c = [prev[k]] if k in prev else []
            for i, j in top:
                T = Ps[d]["A"][i] - Ps[d]["L"][j]; rp = Ps[d]["ra"][i] + Ps[d]["rl"][j] + "E"
                c.append((max(rel_err([(rp, T)], y[k]), 1e-9), len(rp), rp))
            c.sort(); prev[k] = c[0]; rel, _, rp = c[0]; chk = mp_check(rp, f, pts, var)
            rec = dict(target=k, nvar=nv, depth=d, n_trees=cnt[d], rel_rms_grid=rel, rpn=rp, K=len(rp), **(chk or {}),
                       exact=bool(chk and chk["rel_rms_mp"] < EXACT), formula=formula(rp, var))
            out1.write(json.dumps(rec) + "\n"); out1.flush(); print(json.dumps(rec), flush=True)
        print(f"# depth {d} single scan {time.time() - t0:.1f}s", flush=True)
    sols = {}  # width: y ~ a + sum_k b_k T_k, K = 1..5, depth 2..4
    for d in (2, 3, 4):
        t0 = time.time()
        if d <= 3: ex, nlib = best_pair_exhaustive(Ps[d], np.stack([v for _, _, v in jobs], 1))
        for n, (k, link, v) in enumerate(jobs):
            for K in range(1, 6):
                if K == 1:
                    cur = add_best(Ps[d], [], v)
                    if d == 4: cur = min([cur, sols[(k, link, 3, 1)]], key=lambda s: rel_err(s, v))
                elif K == 2 and d <= 3: cur = ex[n]
                else:
                    cands = [add_best(Ps[d], cur, v)]
                    if d == 4: cands += [add_best(Ps[d], sols[(k, link, 3, K - 1)], v), sols[(k, link, 3, K)]]
                    cur = min(cands, key=lambda s: rel_err(s, v))
                sols[(k, link, d, K)] = cur; e = rel_err(cur, v)
                w = weights([t for _, t in cur], v); Q = basis(N, [t for _, t in cur])
                e_orig = e if link == "id" else float(np.linalg.norm(np.exp(Q @ (Q.T @ v)) - y[k]) / np.linalg.norm(y[k] - y[k].mean()))
                rec = dict(target=k, nvar=nv, link=link, depth=d, K=K, rel_rms=e_orig, rel_rms_link=e,
                           method="exhaustive" if (K == 2 and d <= 3) or K == 1 else "greedy", trees=[r for r, _ in cur],
                           weights=w)
                outw.write(json.dumps(rec) + "\n"); outw.flush()
                if K < 5 and e < 1e-9:  # already exact: larger K cannot help
                    for K2 in range(K + 1, 6): sols[(k, link, d, K2)] = cur; outw.write(json.dumps(dict(rec, K=K2)) + "\n")
                    break
        print(f"# width depth {d} {time.time() - t0:.1f}s", flush=True)

def complex_check():
    """Brute force over ALL 2,090,916 one-variable depth-4 trees, complex ones included, with complex a, b:
    confirms the real-only restriction loses nothing (same best errors)."""
    x = np.linspace(0.2, 2, 200); V, R = levels(dict(zip("1x", [np.ones(200), x])), 4)[3]
    Y = np.stack([f(np, x) for f in T1.values()], 1); Yc = Y - Y.mean(0); Syy = (Yc ** 2).sum(0); best = np.full(len(T1), np.inf)
    for i in range(0, len(V), 20):
        F = ceml(V[i:i + 20, None], V[None]).reshape(-1, 200)
        with np.errstate(all="ignore"): ok = np.isfinite(F).all(1) & (np.abs(F) < CAP).all(1); Fc = np.where(ok[:, None], F - F.mean(1, keepdims=True), 0)
        n = (np.abs(Fc) ** 2).sum(1); rss = Syy - np.abs(np.conj(Fc) @ Yc) ** 2 / np.maximum(n, 1e-300)[:, None]
        best = np.minimum(best, np.where((n > 1e-20)[:, None], rss, np.inf).min(0))
    for k, b in zip(T1, best): print(json.dumps(dict(target=k, depth=4, rel_rms_complex_bruteforce=float(np.sqrt(max(b, 0) / Syy[list(T1).index(k)])))))

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]; FLOOR = 1e-16
    S = [json.loads(l) for v in (1, 2) for l in open(f"results/atlas_single_{v}v.jsonl")]
    names = list(dict.fromkeys(r["target"] for r in S)); fig, ax = plt.subplots(5, 5, figsize=(15, 13), sharex=True, sharey=True)
    for a, nm in zip(ax.flat, names):
        R = sorted([r for r in S if r["target"] == nm], key=lambda r: r["depth"])
        for key, c, m, lab in (("rel_rms_mp", C[0], "o", "relative RMS"), ("rel_max_mp", C[1], "s", "relative max")):
            a.plot([r["depth"] for r in R], [max(r[key], FLOOR) for r in R], color=c, marker=m, ms=7, lw=2, label=lab)
        ex = [r["depth"] for r in R if r["exact"]]
        if ex: a.text(ex[0], 1e-12, f"exact from d={ex[0]}", fontsize=9, ha="left" if ex[0] < 3 else "right", va="bottom")
        a.set_title(f"{nm}  ({R[0]['nvar']} var)", fontsize=11); a.set_yscale("log"); a.grid(alpha=.25, lw=.5)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax.flat[len(names):]: a.axis("off")
    for a in ax[-1]: a.set_xlabel("tree depth d"); a.set_xticks([1, 2, 3, 4])
    for a in ax[:, 0]: a.set_ylabel("error / sd(f)")
    ax[0, 0].legend(fontsize=9, loc="center left"); fig.suptitle("Best single depth-<=d EML tree, affine fit a + b·T (exhaustive; exact shown at 1e-16)", fontsize=13)
    fig.tight_layout(); fig.savefig("figures/atlas_error_vs_depth.png", dpi=130)
    W = [json.loads(l) for v in (1, 2) for l in open(f"results/atlas_width_{v}v.jsonl")]
    names = [n for n in dict.fromkeys(r["target"] for r in W) if not any(r["exact"] for r in S if r["target"] == n)]
    fig, ax = plt.subplots(3, 6, figsize=(17, 9), sharex=True, sharey=True)
    for a, nm in zip(ax.flat, names):
        for d, c, m in zip((2, 3, 4), C, "o^s"):
            R = sorted([r for r in W if r["target"] == nm and r["link"] == "id" and r["depth"] == d], key=lambda r: r["K"])
            a.plot([r["K"] for r in R], [max(r["rel_rms"], FLOOR) for r in R], color=c, marker=m, ms=7, lw=2, label=f"depth <= {d}")
        a.axhline(1e-6, color="#888", lw=1, ls=":"); a.set_title(nm, fontsize=11); a.set_yscale("log"); a.grid(alpha=.25, lw=.5)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax.flat[len(names):]: a.axis("off")
    for a in ax[-1]: a.set_xlabel("width K (trees in the sum)"); a.set_xticks([1, 2, 3, 4, 5])
    for a in ax[:, 0]: a.set_ylabel("relative RMS error")
    ax[0, 0].legend(fontsize=9); fig.suptitle("Width vs depth: y ~ a + sum_k b_k T_k (identity link; dotted line = 1e-6; targets not exact at depth 4)", fontsize=13)
    fig.tight_layout(); fig.savefig("figures/atlas_width.png", dpi=130)

if __name__ == "__main__":
    {"plot": plot, "cplx": complex_check}.get(sys.argv[1], lambda: main(int(sys.argv[1])))()
