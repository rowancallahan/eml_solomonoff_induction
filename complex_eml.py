"""Complex-weight EML units + sparse output layer (depth 1-3), exact BIC + bits scoring.
  E[y] = linkinv(a + Re sum_k b_k T_k(x)),  b_k complex (2 real params) when T_k is complex on the data.
Units (EML form; the input of every node is a complex affine combination of variables / children):
  X  x_j                                   depth 0
  E  eml(w.x, 1) = exp(w.x)                depth 1   (w complex: damped oscillation, sin, cos)
  L  e - eml(1, x_a + w.x_b + c0) = ln(.)  depth 1   (ln(x+iy): Re = ln|.|, Im = atan2; ln(x+K): MM)
  P  eml(c*ln x, 1) = x^c                  depth 2
  S  ln(e^{wx} - e^{-wx})                  depth 2   (w = i: ln(2i sin x) -> Snell, projectile under log link)
  C  ln(e^{wx} + e^{-wx})                  depth 2
  H  ln(x^n + K)                           depth 3   (Hill under log link)
Prior (an extra layer on top of the 1-only EML grammar, NOT Solomonoff over {1, eml}): unit bits = log2(#kinds)
+ log2(p) per variable + sum of weight bits (WB table; an imaginary part costs I_BITS extra). A selected unit's
weights may be freed: each free real part then costs 1/2 log2 N bits instead of its WB bits (BIC/MDL approximation).
Output coefficients and the intercept are free: 1/2 ln N nats per real parameter (complex b = 2)."""
import itertools, numpy as np
from scipy.optimize import least_squares

WB = {0: 0, 1: 1, 2: 3, .5: 3, 1.5: 5, 3: 5, .25: 5}  # bits of a real part by |value| (+1 sign bit folded in)
I_BITS = 2                                             # fixed extra cost for using i
wbits = lambda w: WB[abs(w.real)] + (I_BITS + WB[abs(w.imag)] if w.imag else 0)
DEPTH = dict(X=0, E=1, L=1, P=2, S=2, C=2, H=3)
R, IM = [0, .25, .5, 1, 2, -.25, -.5, -1, -2], [0, .5, 1, 1.5, 2, 3, -.5, -1, -1.5, -2, -3]

def ueval(u, X, w=None):
    k, v = u["kind"], u["vars"]; w = u["w"] if w is None else w; Z = X[:, list(v)] + 0j
    with np.errstate(all="ignore"):
        if k == "X": return Z[:, 0]
        if k == "E": return np.exp(Z @ w)
        if k == "L": return np.log(Z[:, 0] + Z[:, 1:] @ w[:-1] + w[-1])
        if k == "P": return np.exp(w[0] * np.log(Z[:, 0]))
        if k == "S": return np.log(np.exp(w[0] * Z[:, 0]) - np.exp(-w[0] * Z[:, 0]))
        if k == "C": return np.log(np.exp(w[0] * Z[:, 0]) + np.exp(-w[0] * Z[:, 0]))
        if k == "H": return np.log(np.exp(w[0] * np.log(Z[:, 0])) + w[1])

def cols(v):  # real design columns of Re(b v): those of [Re v, -Im v] that vary; None if constant / non-finite
    if not np.isfinite(v).all() or np.abs(v).max() > 1e12: return None
    ok = [np.ptp(c) > 1e-9 * (np.abs(v).max() + 1e-300) for c in (v.real, v.imag)]
    return np.stack([c for c, o in zip((v.real, -v.imag), ok) if o], 1) if any(ok) else None

parts = lambda v: [np.ptp(c) > 1e-9 * (np.abs(v).max() + 1e-300) for c in (v.real, v.imag)]

def units(p):
    U = [("X", (j,), []) for j in range(p)]
    for j in range(p):
        U += [("E", (j,), [complex(r, m)]) for r in R for m in IM if r or m]
        U += [("L", (j,), [c]) for c in (0, .5, 1, 2, -.5, -1, -2, 1j, -1j, 1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j)]
        U += [("P", (j,), [c]) for c in (.5, -.5, -1, 1.5, -1.5, 2, -2, 3, -3)]
        U += [(k, (j,), [w]) for k in "SC" for w in (.5j, 1j, 1.5j, 2j, 3j, .5, 1, 2)]
        U += [("H", (j,), [n, K]) for n in (1.5, 2, 3) for K in (.5, 1, 2)]
    for a, b in itertools.permutations(range(p), 2):
        U += [("L", (a, b), [w, 0]) for w in (1, -1, 1j, -1j, 1 + 1j, 1 - 1j, 2, .5, 2j, .5j)]
        if a < b: U += [("E", (a, b), [w1, w2]) for w1 in (1, -1, 1j, .5) for w2 in (1, -1, 1j, -1j, .5, -.5)]
    return [dict(kind=k, vars=v, w=np.array(w, complex), depth=DEPTH[k],
                 bits=np.log2(7) + len(v) * np.log2(max(p, 2)) + sum(wbits(complex(x)) for x in w)) for k, v, w in U]

def library(X, seed=0):
    """Units evaluated on X, deduplicated by the real span of {Re T, Im T} at fingerprint points (cheapest kept)."""
    P = np.random.default_rng(seed).uniform(X.min(0), X.max(0), (24, X.shape[1])); keep, out = set(), []
    for u in sorted(units(X.shape[1]), key=lambda u: u["bits"]):
        c, f = cols(ueval(u, X)), cols(ueval(u, P))
        if c is None or f is None or f.shape[1] != c.shape[1]: continue
        pr = parts(ueval(u, X))
        for ps in ([pr, [True, False], [False, True]] if all(pr) else [pr]):  # complex unit: Re(b T), b complex / real / imaginary
            sel = [q for q in range(2) if ps[q]] if all(pr) else list(range(c.shape[1]))
            Q = np.linalg.qr(f[:, sel] - f[:, sel].mean(0))[0]; key = (len(sel), np.round(Q @ Q.T, 5).tobytes())
            if key not in keep: keep.add(key); out.append(dict(u, C=c[:, sel], parts=ps, bits=u["bits"] + np.log2(3) * all(pr)))
    return out

def working(y, link):  # working response and weights for the linear screen
    if link == "id": return y, np.ones_like(y)
    mu = np.maximum(y, .02 * np.abs(y).max()); return np.log(mu), mu ** 2 / np.mean(mu ** 2)

def screen(lib, y, link, top=40, keep=15):
    """Approximate score of unit sets (<= 3) by weighted LS at grid weights: all singles, the best `top` singles x all
    units, then (the best `top` pairs + the best 3 pairs through each top single) x all units, then two passes of
    1-swap local search around the best `keep` sets. Returns the best `keep` sets."""
    t, wt = working(y, link); sw = np.sqrt(wt); N = len(y)
    A = [sw[:, None] * (u["C"] - wt @ u["C"] / wt.sum()) for u in lib]; r0 = sw * (t - wt @ t / wt.sum())
    pen = np.array([u["bits"] * np.log(2) + u["C"].shape[1] / 2 * np.log(N) for u in lib])
    def score(S):
        M = np.concatenate([A[k] for k in S], 1); r = r0 - M @ np.linalg.lstsq(M, r0, rcond=None)[0]
        return -N / 2 * np.log(r @ r / N + 1e-300) - pen[list(S)].sum()
    sc = {(k,): score((k,)) for k in range(len(lib))}
    for s in (2, 3):
        prev = sorted((S for S in sc if len(S) == s - 1), key=lambda S: -sc[S]); tops = [S[0] for S in sorted(
            (S for S in sc if len(S) == 1), key=lambda S: -sc[S])[:top]]  # + the best 3 (s-1)-sets through each top single
        base = set(prev[:top]) | {S for k in tops for S in [T for T in prev if k in T][:3]}
        for S in base:
            for k in range(len(lib)):
                T = tuple(sorted(set(S) | {k}))
                if len(T) == s and T not in sc: sc[T] = score(T)
    for _ in range(2):  # 1-swap local search around the best `keep` sets
        for S in sorted(sc, key=lambda S: -sc[S])[:keep]:
            for i, k in itertools.product(range(len(S)), range(len(lib))):
                T = tuple(sorted(set(S[:i] + S[i + 1:]) | {k}))
                if len(T) == len(S) and T not in sc: sc[T] = score(T)
    return sorted(sc, key=lambda S: -sc[S])[:keep]

def fit(lib, S, free, X, y, link, th0=None, nfev=80):
    """Nonlinear LS of intercept, output coefs and the freed weights. free[i]: unit i's weights are free.
    Returns dict(theta, se, rss, mu, npar, bits)."""
    U = [lib[k] for k in S]; N = len(y)
    fw = [(i, j, part) for i, u in enumerate(U) if free[i] for j, w in enumerate(u["w"]) if w != 0
          for part in ("re", "im") if (w.real if part == "re" else w.imag) != 0]
    nb = [u["C"].shape[1] for u in U]
    def eta(th, X):
        W = [u["w"].copy() for u in U]
        for (i, j, part), v in zip(fw, th[1 + sum(nb):]):
            W[i][j] = complex(v, W[i][j].imag) if part == "re" else complex(W[i][j].real, v)
        e, o = th[0] + 0 * X[:, 0], 1
        for u, w, n in zip(U, W, nb):
            v = ueval(u, X, w); c = [v.real, -v.imag]; c = [c[q] for q in range(2) if u["parts"][q]]
            e = e + sum(th[o + q] * c[q] for q in range(n)); o += n
        return e, W
    lk = (lambda e: e) if link == "id" else (lambda e: np.exp(np.clip(e, -700, 700)))
    if th0 is None:
        t, wt = working(y, link); M = np.c_[np.ones(N), np.concatenate([u["C"] for u in U], 1)]
        th0 = np.r_[np.linalg.lstsq(M * np.sqrt(wt)[:, None], t * np.sqrt(wt), rcond=None)[0],
                    [getattr(U[i]["w"][j], part + "al" if part == "re" else "imag") for i, j, part in fw]]
    res = least_squares(lambda th: np.nan_to_num(lk(eta(th, X)[0]) - y, nan=1e6, posinf=1e6, neginf=-1e6), th0, method="lm", max_nfev=nfev)
    rss = np.sum(res.fun ** 2); J = res.jac
    se = np.sqrt(np.maximum(np.diag(rss / N * np.linalg.pinv(J.T @ J)), 0))
    bits = sum(u["bits"] - (sum(WB[abs(w.real)] + (WB[abs(w.imag)] if w.imag else 0) for w in u["w"]) if f else 0)
               for u, f in zip(U, free))  # freed weights: drop their grid bits (keep I_BITS), pay BIC below
    return dict(S=S, free=tuple(free), link=link, theta=res.x, se=se, rss=rss, npar=len(res.x), bits=bits, fw=fw,
                predict=lambda Xn, th=None: lk(eta(res.x if th is None else th, Xn)[0]), eta=eta, lk=lk)

def score(m, N): return -N / 2 * np.log(m["rss"] / N + 1e-300) - m["bits"] * np.log(2) - m["npar"] / 2 * np.log(N)

def posterior(X, y, links=("id", "log"), keep=15):
    lib, N, out = library(X), len(y), []
    for link in links:
        if link == "log" and (y <= 0).mean() > .05: continue
        sets = {tuple(sorted(T)) for S in screen(lib, y, link, keep=keep) for r in range(1, len(S) + 1)
                for T in itertools.combinations(S, r)}
        for S in sets:
            for free in itertools.product((False, True), repeat=len(S)):
                if any(f and not np.any(lib[k]["w"]) for f, k in zip(free, S)): continue  # nothing to free
                m = fit(lib, S, free, X, y, link); m["score"] = score(m, N)
                if np.isfinite(m["score"]): out.append(m)
    out.sort(key=lambda m: -m["score"]); w = np.exp([m["score"] - out[0]["score"] for m in out])
    fm = {}  # function-level mass: formulas that compute the same fitted function are pooled
    for m, wi in zip(out, w / w.sum()):
        m["mass"], m["fkey"] = wi, tuple(np.round(m["predict"](X) / np.abs(y).max(), 4)); fm[m["fkey"]] = fm.get(m["fkey"], 0) + wi
    for m in out: m["fmass"] = fm[m["fkey"]]
    return lib, out

def describe(m, lib, names=None):
    """Formula string with coefficients +- sd."""
    names = names or [f"x{j + 1}" for j in range(9)]; th, se, o = m["theta"], m["se"], 1
    fwv = {(i, j, part): (v, s) for (i, j, part), v, s in zip(m["fw"], th[o + sum(lib[k]["C"].shape[1] for k in m["S"]):],
                                                                     se[o + sum(lib[k]["C"].shape[1] for k in m["S"]):])}
    def wstr(i, j, w):  # freed parts shown as value±sd, grid parts exact
        pt = lambda part, v, sg: (f"{fwv[(i, j, part)][0]:{sg}.4g}±{fwv[(i, j, part)][1]:.2g}" if (i, j, part) in fwv else f"{v:{sg}g}")
        return f"({pt('re', w.real, '')}{pt('im', w.imag, '+')}i)" if w.imag else (f"({pt('re', w.real, '')})" if (i, j, "re") in fwv else f"{w.real:g}")
    terms = []
    for i, k in enumerate(m["S"]):
        u = lib[k]; v = [names[j] for j in u["vars"]]; ws = [wstr(i, j, w) for j, w in enumerate(u["w"])]
        T = dict(X=lambda: v[0], E=lambda: "exp(" + "+".join(f"{a}·{b}" for a, b in zip(ws, v)) + ")",
                 L=lambda: f"ln({v[0]}" + "".join(f"+{a}·{b}" for a, b in zip(ws[:-1], v[1:])) + f"+{ws[-1]})",
                 P=lambda: f"{v[0]}^{ws[0]}", S=lambda: f"ln(e^({ws[0]}{v[0]})-e^(-{ws[0]}{v[0]}))",
                 C=lambda: f"ln(e^({ws[0]}{v[0]})+e^(-{ws[0]}{v[0]}))", H=lambda: f"ln({v[0]}^{ws[0]}+{ws[1]})")[u["kind"]]()
        n = u["C"].shape[1]
        b = (f"{th[o]:.4g}±{se[o]:.2g}" + (f" {th[o + 1]:+.4g}i±{se[o + 1]:.2g}" if n == 2 else "")) if u["parts"][0] \
            else f"{th[o]:.4g}i±{se[o]:.2g}"
        terms.append(f"({b})·{T}" if u["parts"] == [True, False] else f"Re[({b})·{T}]"); o += n
    body = f"{th[0]:.4g} + " + " + ".join(terms)
    return f"exp({body})" if m["link"] == "log" else body

def refit_check(m, lib, Xg, fg, tol=1e-6):
    """Exact recovery: refit free constants (intercept, b, freed weights) to the noiseless target at fresh points;
    snapped grid weights stay fixed. Exact = max rel error < tol and no term refits to ~0."""
    U = [lib[k] for k in m["S"]]
    lib2 = [dict(u, C=np.stack([c for c, q in zip((v.real, -v.imag), u["parts"]) if q], 1)) for u in U for v in [ueval(u, Xg)]]
    if not all(np.isfinite(u["C"]).all() for u in lib2): return False, np.inf
    m2 = fit(lib2, tuple(range(len(U))), m["free"], Xg, fg, m["link"], th0=m["theta"], nfev=4000)
    err = np.abs(m2["predict"](Xg) - fg).max() / np.abs(fg).max(); o, small = 1, False
    for u in lib2:
        n = u["C"].shape[1]; small |= np.linalg.norm(m2["theta"][o:o + n]) * u["C"].std(0).max() < 1e-6 * fg.std(); o += n
    nb = sum(u["C"].shape[1] for u in lib2); small |= bool(np.any(np.abs(m2["theta"][1 + nb:]) < 1e-6))  # freed weight -> 0
    return bool(err < tol and not small), float(err)
