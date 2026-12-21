"""Macro grammar over EML: a deliberate prior re-weighting toward named symbols (sin, sqrt, x^2, ...).
Pure EML (Solomonoff prior over eml trees, wide_eml.py) stays the reference: every macro below has a pure-EML
expansion (MACRO_EML, checked numerically at import), but its prior cost is a CHOSEN description length (BITS),
not the length of that expansion (sin is 367 EML symbols ~ 600 bits; here 3.5 bits). Learnable reals c are NOT
EML terms (EML numbers are countable); they are parameters, like a and b of the width layer, charged by BIC.

Model (inside the existing width layer and link):  E[y] = linkinv(a + sum_k b_k col_k(x; theta_k)),  link in {id, log}
  col = G | ln G | ln(G + c);   G = macro expression of depth <= 2 over leaves x_j and scaled leaves c*x_j
  level 1 = unary(L0) | binary(L0, L0);   level 2 = unary(L1) | binary(L1u, L1u) | binary(L0, L1)  (L1u = unary L1)
  at most 2 constants per column. Score = Gaussian profile log-lik - (#free params / 2) ln N - ln2 * (rational bits)
  + log prior(bits) (wide_eml.log_prior: 2^-bits per column, width ~ Poisson(1)). Links: id, log, log (2 IRLS pilots).
  i (imaginary unit) is a named leaf, used as exp(i c x) and i exp(i c x); columns are real parts.
usage: python macro_eml.py redundancy > results/classic_redundancy.jsonl ;  python macro_eml.py table"""
import itertools, json, sys, numpy as np
from fractions import Fraction
from scipy.optimize import least_squares
import wide_eml as W

# ---- macros: pure-EML expansion (RPN template, 'E' = eml, {a},{b} = arguments; from notes/lean_table.md) ----
NEG = "111{a}1EEE1EE11E1EE"
MACRO_EML = dict(exp="{a}1E", ln="11{a}E1EE", sub="11{a}E1EE{b}1EE", neg=NEG, inv="111{a}EE1EE11E1EE1E",
                 mul="1111{b}EE1EE{a}E1EE1E", div="111{b}EE1EE1{a}E1EE1E", add="11{a}E1EE" + NEG.replace("{a}", "{b}") + "1EE")
MACRO_EML["sq"] = MACRO_EML["mul"].replace("{b}", "{a}")
MACRO_EML["cube"] = MACRO_EML["mul"].replace("{b}", MACRO_EML["sq"])
TWO = MACRO_EML["sub"].format(a="1", b="11111EEE1EE11E1EE")  # 1 - (-1)
MACRO_EML["sqrt"] = MACRO_EML["exp"].format(a=MACRO_EML["div"].format(a=MACRO_EML["ln"], b=TWO))
TRIG_EML = dict(sin=(367, 42), cos=(285, 48))  # Lean-certified sizes (K, depth); too long to template here
#        bits   why (chosen, not derived)
BITS = dict(add=2, mul=2, sub=2.5, div=2.5,      # arithmetic: the most frequent operators in physics laws
            sq=2.5, inv=3, sqrt=3, cube=4,       # small powers (any power law is free in the log link anyway)
            exp=3, ln=3, sin=3.5, cos=3.5,       # elementary transcendentals; trig 0.5 bit dearer
            neg=4)                               # rarely needed: the sign of b absorbs it
IBITS = 3.0  # the imaginary unit i as a named constant leaf (EML tree K = 83, notes/lean_table.md)
CBITS, WRAP = 2.0, dict(id=0.0, ln=1.0, lnc=3.0)  # extra bits for a scaled leaf c*x; column wrapper G, ln G, ln(G+c)
U = dict(sq=lambda a, m: a * a, cube=lambda a, m: a * a * a, sqrt=lambda a, m: m.sqrt(a), inv=lambda a, m: 1 / a,
         neg=lambda a, m: -a, exp=lambda a, m: m.exp(a), ln=lambda a, m: m.log(a), sin=lambda a, m: m.sin(a), cos=lambda a, m: m.cos(a))
B2 = dict(add=lambda a, b: a + b, sub=lambda a, b: a - b, mul=lambda a, b: a * b, div=lambda a, b: a / b)

def rpn(s, x):  # evaluate an RPN EML key at complex x -> (value, depth)
    st = []
    for ch in s:
        if ch == "E": (r, dr), (l, dl) = st.pop(), st.pop(); st.append((np.exp(l) - np.log(r), 1 + max(dl, dr)))
        else: st.append((1 + 0j if ch == "1" else x, 0))
    assert len(st) == 1; return st[0]

def macro_table(p=1):  # (macro, EML K, EML depth, Solomonoff bits of the expansion, chosen bits)
    out, x, y = [], 0.7 + 0j, 1.3 + 0j
    for m, t in MACRO_EML.items():
        s = t.format(a="x", b="y"); v, d = rpn(s.replace("y", "1") if "{b}" not in t else s.replace("y", "x"), x)
        ref = U[m](x, np) if m in U else B2[m](x, x)
        assert abs(v - ref) < 1e-9, (m, v, ref)  # fail loudly if an expansion is wrong
        nE = s.count("E"); out.append((m, len(s), d, nE + (len(s) - nE) * (1 + np.log2(p + 1)), BITS[m]))
    return out + [(m, K, d, (K - 1) / 2 + (K + 1) / 2 * (1 + np.log2(p + 1)), BITS[m]) for m, (K, d) in TRIG_EML.items()]

# ---- expressions: ('x', j) | ('cx', j) = c*x_j | (unary, e) | (binary, e, f);  column = (kind, G) ----
def ncon(e): return 1 if e[0] in ("cx", "ix") else 0 if e[0] in ("x", "i") else sum(ncon(c) for c in e[1:])
def ncol(col): return ncon(col[1]) + (col[0] == "lnc")
def bits(e, p):
    if e[0] == "i": return IBITS
    if e[0] in ("x", "cx", "ix"): return 1 + np.log2(p) + (CBITS if e[0] != "x" else 0) + (IBITS if e[0] == "ix" else 0)
    return BITS[e[0]] + sum(bits(c, p) for c in e[1:])

def ev(e, X, th, m=np):  # th: iterator over constants (depth-first order)
    if e[0] == "x": return X[:, e[1]]
    if e[0] == "cx": return next(th) * X[:, e[1]]
    if e[0] == "ix": return 1j * next(th) * X[:, e[1]]
    if e[0] == "i": return 1j + 0 * X[:, 0]
    if e[0] in U: return U[e[0]](ev(e[1], X, th, m), m)
    return B2[e[0]](ev(e[1], X, th, m), ev(e[2], X, th, m))

def evcol(col, X, th, m=np):
    th = iter(th); g = ev(col[1], X, th, m)  # columns are real parts (complex only via the i leaves)
    return m.real(g if col[0] == "id" else m.log(g) if col[0] == "ln" else m.log(g + next(th)))

def show(e):
    if e[0] == "x": return f"x{e[1] + 1}"
    if e[0] == "cx": return f"c*x{e[1] + 1}"
    if e[0] == "ix": return f"i*c*x{e[1] + 1}"
    if e[0] == "i": return "i"
    return f"{e[0]}({', '.join(show(c) for c in e[1:])})"
def showcol(col): return show(col[1]) if col[0] == "id" else f"ln({show(col[1])})" if col[0] == "ln" else f"ln({show(col[1])} + c)"

def grammar(p, trig=True):
    """trig=False drops sin/cos: then oscillations need the complex leaf i (Re exp(i c x) = cos cx, Re(i exp(i c x)) = -sin cx)."""
    L0 = [("x", j) for j in range(p)]; C0 = [("cx", j) for j in range(p)]
    Uk = [u for u in U if trig or u not in ("sin", "cos")]
    L1u = [(u, a) for u in Uk for a in L0] + [(u, c) for u in ("sin", "cos", "exp") if u in Uk for c in C0]
    L1u += [("exp", ("ix", j)) for j in range(p)]
    L1b = [(b, L0[i], L0[j]) for b in B2 for i in range(p) for j in range(p)
           if (i < j if b in ("add", "mul") else i != j) or (i == j and b in ("add", "mul"))]
    L1b += [("add", a, c) for a in L0 for c in C0 if a[1] != c[1]]
    L2 = [("mul", ("i",), ("exp", ("ix", j))) for j in range(p)]
    L2 += [(u, a) for u in Uk for a in L1u + L1b if not (u in ("exp", "ln") and a[0] in ("ln", "exp"))]
    L2 += [(b, L1u[i], L1u[j]) for b in B2 for i in range(len(L1u)) for j in range(len(L1u)) if (i < j if b in ("add", "mul") else i != j)]
    L2 += [(b, a, f) for b in B2 for a in L0 + C0 for f in L1u + L1b if not (a[0] == "cx" and b in ("mul", "div"))]
    L2 += [("div", f, a) for a in L0 for f in L1u + L1b]
    return [e for e in L0 + L1u + L1b + L2 if ncon(e) <= 2]

def cgrid(col, X, cap=48):  # grid of constant values for screening (inits for the nonlinear fit)
    opts = []
    def scaled(e, parent):
        if e[0] in ("cx", "ix"):
            r = np.ptp(X[:, e[1]]) + 1e-12
            if parent in ("sin", "cos") or e[0] == "ix": opts.append([k * np.pi / r for k in np.arange(.25, 8.01, .25)])
            elif parent == "exp": opts.append([s * k / r for s in (1, -1) for k in (.25, .5, 1, 2, 4, 8)])
            else: opts.append([s * k for s in (1, -1) for k in (.1, .3, 1, 3)])
        for c in e[1:] if e[0] not in ("x", "cx", "ix", "i") else []: scaled(c, e[0])
    scaled(col[1], None)
    grid = [list(t) for t in itertools.product(*opts)] or [[]]
    if len(grid) > cap: grid = [grid[i] for i in sorted(np.random.default_rng(len(grid)).choice(len(grid), cap, replace=False))]
    if col[0] != "lnc": return grid
    out = []
    for g0 in grid:
        G = ev(col[1], X, iter(g0)).real; med = np.median(np.abs(G)) + 1e-12
        cs = [k * med for k in (.01, .03, .1, .2, .3, .5, 1, 2, 3, 10)] + ([-k * G.min() for k in (.3, .6, .9, .97)] if G.min() > 0 else [])
        out += [g0 + [c] for c in cs if np.all(G + c > 0)]
    return out if len(out) <= cap else [out[i] for i in sorted(np.random.default_rng(len(out)).choice(len(out), cap, replace=False))]

def library(X, seed=0, trig=True):
    """All columns (kind, G, theta-init) finite on X, deduped per kind by affine fingerprint (cheapest kept)."""
    N, p = X.shape; P = np.r_[X, np.random.default_rng(seed).uniform(X.min(0), X.max(0), (16, p))]
    cols, V, Bt = [], [], []
    with np.errstate(all="ignore"):
        for e in grammar(p, trig):
            for kind in ("id", "ln", "lnc"):
                col = (kind, e)
                if ncol(col) > 2: continue
                for th in cgrid(col, P, cap=48 if p <= 2 else 16):
                    v = evcol(col, P, th)
                    if np.isfinite(v).all() and np.abs(v).max() < 1e12 and np.ptp(v[:N]) > 1e-9 * (1 + np.abs(v[:N]).max()):
                        cols.append((col, tuple(th))); V.append(v); Bt.append(bits(e, p) + WRAP[kind])
    V, Bt = np.array(V), np.array(Bt)
    key = lambda v: W.affine_key(v[:N + 16] + 0j)
    keep = {}
    for i in np.argsort(Bt, kind="stable"): keep.setdefault(key(V[i]), i)
    keep.pop(None, None); i = sorted(keep.values())
    return dict(cols=[cols[k] for k in i], bits=Bt[i], Phi=V[i, :N].T, p=p)

def working(Phi, y, link, pilot=None):
    """Weighted-LS working space (as wide_eml.standardize). Log link: one IRLS step around the pilot fit mu,
    t = log mu + (y - mu)/mu, w = mu^2, with mu floored at 1e-6 max|y| (wide_eml floors at 2%, which clips
    targets that approach 0, e.g. Hill curves, and lets wrong formulas fit the clipped floor)."""
    if link == "id": t, w = y, np.ones_like(y)
    else:
        mu = np.maximum(y if pilot is None else pilot, 1e-6 * np.abs(y).max())
        t, w = np.log(mu) + (y - mu) / mu * (pilot is not None), mu ** 2 / np.mean(mu ** 2)
    sw = np.sqrt(w); A = sw[:, None] * (Phi - w @ Phi / w.sum()); A = A / np.linalg.norm(A, axis=0)
    return A, sw * (t - w @ t / w.sum())

def screen(A, r0, lp, B=100, smax=4, M=24):  # = wide_eml.screen on a precomputed working space
    N, K = A.shape; c = A.T @ r0; C = A.T @ A; yy = r0 @ r0
    with np.errstate(all="ignore"): ex2 = (c[:, None] ** 2 + c[None] ** 2 - 2 * c[:, None] * c[None] * C) / (1 - C ** 2)
    ex2[~np.isfinite(ex2) | (np.abs(C) > 1 - 1e-9)] = -np.inf
    sc2 = -N / 2 * np.log(np.maximum(yy - ex2, 1e-300) / N) - np.log(N) + lp[:, None] + lp[None]; sc2[np.tril_indices(K)] = -np.inf
    sets = [(k,) for k in range(K)] + [tuple(ij) for ij in np.argwhere(sc2 >= np.sort(sc2.ravel())[-B])][:B]; beam = sets[K:]
    for s in range(3, smax + 1):
        new = set()
        for S in beam:
            Q = np.linalg.qr(A[:, list(S)])[0]; r = r0 - Q @ (Q.T @ r0); R = A - Q @ (Q.T @ A)
            g = (R.T @ r) ** 2 / np.maximum((R ** 2).sum(0), 1e-12); g[list(S)] = -np.inf
            new |= {tuple(sorted(S + (k,))) for k in np.argsort(-(g / (r @ r) * N / 2 + lp))[:min(20, K - len(S))]}
        new = list(new); beam = [new[i] for i in np.argsort(-W.approx_scores(A, r0, lp, new))[:B]]; sets += beam
    return sets + [S for s in range(3, smax + 1) for S in itertools.combinations(sorted(np.argsort(lp)[::-1][:M]), s)]

def prune(lib, A, r0, keep=1000, cheap=300):
    """Cap the library for the K x K screen: all `cheap` cheapest columns + the best by max |corr| with the working
    response and with the residuals of the best 5 cheap sets and the 20 best and 30 cheapest single columns (so weak-alone partners survive)."""
    K = len(lib["bits"])
    if K <= keep: return np.arange(K)
    lp = W.log_prior(lib["bits"]); ch = np.argsort(lib["bits"], kind="stable")[:cheap]
    sets = screen(A[:, ch], r0, lp[ch]); sc = W.approx_scores(A[:, ch], r0, lp[ch], sets)
    R = [r0] + [r0 - (Q := np.linalg.qr(A[:, ch[list(sets[i])]])[0]) @ (Q.T @ r0) for i in np.argsort(-sc)[:5]]
    c0 = A.T @ r0; R += [r0 - c0[j] * A[:, j] for j in list(np.argsort(-np.abs(c0))[:20]) + list(ch[:30])]  # after 20 best / 30 cheapest singles
    score = np.max([np.abs(A.T @ (r / np.linalg.norm(r))) for r in R], 0) * np.sqrt(len(r0)) + lp / 4
    out, per = set(ch), {}  # at most 4 constant-grid variants per column, so the screen sees distinct structures
    for i in np.argsort(-score):
        k = str(lib["cols"][i][0]); per[k] = per.get(k, 0) + 1
        if per[k] <= 4: out.add(i)
        if len(out) >= keep: break
    return np.array(sorted(out))

# ---- exact scoring of a set: nonlinear least squares on the y scale ----
def unpack(cols, z, link, X, m=np):  # linear predictor eta (numpy or jax.numpy)
    a, k = z[0], 1 + len(cols); eta = a + 0 * X[:, 0]
    for j, col in enumerate(cols):
        n = ncol(col); eta = eta + z[1 + j] * evcol(col, X, [z[k + i] for i in range(n)], m); k += n
    return eta

def mean(cols, z, link, X):
    with np.errstate(all="ignore"):
        eta = unpack(cols, z, link, X); return np.exp(np.clip(eta, -700, 700)) if link == "log" else eta

def fit(cols, th0, link, X, y, fixed={}, z0=None, tol=1e-10):
    """Fit intercept, b and constants (indices in `fixed` held at given values). Returns z, se, rss, (cov, free).
    No constants: identity link is closed-form LS, log link is LM with the analytic Jacobian on precomputed columns."""
    nth = sum(ncol(c) for c in cols)
    if z0 is None:
        th0 = [t for th in th0 for t in th]
        F = np.stack([evcol(c, X, t) for c, t in zip(cols, np.split(np.array(th0), np.cumsum([ncol(c) for c in cols])[:-1]))], 1).real
        t, w = W.transform(y, link); M = np.c_[np.ones(len(y)), F] * np.sqrt(w)[:, None]
        z0 = np.r_[np.linalg.lstsq(M, t * np.sqrt(w), rcond=None)[0], th0]
    z0 = np.array(z0, float); free = [i for i in range(len(z0)) if i not in fixed]
    for i, v in fixed.items(): z0[i] = float(v)
    if nth == 0:
        M = np.c_[np.ones(len(y)), np.stack([evcol(c, X, []) for c in cols], 1).real]
        if link == "id":
            z = z0.copy(); g = M[:, list(fixed)] @ z0[list(fixed)] if fixed else 0
            z[free] = np.linalg.lstsq(M[:, free], y - g, rcond=None)[0]; r = M @ z - y; J = M[:, free]
            rss = float(r @ r); cov = rss / len(y) * np.linalg.pinv(J.T @ J)
            se = np.zeros(len(z)); se[free] = np.sqrt(np.maximum(np.diag(cov), 0)); return z, se, rss, (cov, free)
        def res(zf):
            z = z0.copy(); z[free] = zf; return np.exp(np.clip(M @ z, -700, 700)) - y
        jac = lambda zf: (res(zf) + y)[:, None] * M[:, free]
    else:
        def res(zf):
            z = z0.copy(); z[free] = zf; r = mean(cols, z, link, X) - y
            return np.where(np.isfinite(r), r, 1e6)
        jac = "2-point"
    r = least_squares(res, z0[free], jac=jac, method="lm", xtol=tol, ftol=tol, gtol=tol, max_nfev=(40 if tol > 1e-12 else 400) * (len(free) + 1))
    z = z0.copy(); z[free] = r.x; rss = float(r.fun @ r.fun); s2 = rss / len(y)
    with np.errstate(all="ignore"): JJ = r.jac.T @ r.jac
    cov = s2 * np.linalg.pinv(JJ) if np.isfinite(JJ).all() and np.isfinite(s2) else np.full(JJ.shape, np.inf)  # overflowed fit
    se = np.zeros(len(z)); se[free] = np.sqrt(np.maximum(np.diag(cov), 0))
    return z, se, rss, (cov, free)

def score(rss, N, nfree, fixed, lpsum):
    return -N / 2 * np.log(rss / N + 1e-300) - nfree / 2 * np.log(N) - np.log(2) * sum(W.rat_bits(v) for v in fixed.values()) + lpsum

def snaps(z, se, skip=1, max_combo=16):  # rational snapping of b and constants (not the intercept)
    near = lambda v, s: sorted({Fraction(round(v * q), q) for q in (1, 2, 3, 4) if round(v * q) and
                                abs(round(v * q) / q - v) < max(4 * s, .02 * abs(v))}, key=lambda r: abs(r - v))[:2]
    opts = [near(v, s) + [None] for v, s in zip(z[skip:], se[skip:])]
    for combo in itertools.islice(itertools.product(*opts), max_combo):
        yield {i + skip: r for i, r in enumerate(combo) if r is not None}

def posterior(X, y, lib=None, trig=True, links=("id", "log", "log"), top=30, nsnap=6):
    """links in order: id; log with the best identity fit as IRLS pilot; log again with the best log fit as pilot
    (one more IRLS step: targets spanning decades, e.g. normal densities, need a pilot that is right in log space)."""
    lib = lib or library(X, trig=trig); N = len(y); out = []; lpf = W.log_prior(lib["bits"])  # prior over the full library
    for li, link in enumerate(links):
        prev = [d for d in out if d["link"] == ("id" if li < 2 else "log")]
        pilot = mean(prev[0]["cols"], prev[0]["z"], prev[0]["link"], X) if prev else None
        A, r0 = working(lib["Phi"], y, link, pilot); idx = prune(lib, A, r0); A, lp = A[:, idx], lpf[idx]
        sets = screen(A, r0, lp); sc = W.approx_scores(A, r0, lp, sets)
        tops, seen = [], {}  # the `top` best DISTINCT structures, each with its 2 best constant-grid inits
        for i in np.argsort(-sc):
            k = tuple(sorted(str(lib["cols"][idx[j]][0]) for j in sets[i])); seen[k] = seen.get(k, 0) + 1
            if seen[k] <= 2: tops.append(sets[i])
            if len(seen) > top: break
        for m in (1, 2):  # plus the best singles and pairs, ranked among themselves (an exact structure with a mis-gridded
            tops += [sets[i] for i in np.argsort(-sc) if len(sets[i]) == m][:top // 2]  # constant screens poorly)
        cand = {tuple(sorted(T)) for S in tops for r in range(1, len(S) + 1) for T in itertools.combinations(S, r)}
        best = {}
        for S in cand:
            cols = [lib["cols"][idx[k]][0] for k in S]; th0 = [lib["cols"][idx[k]][1] for k in S]
            z, se, rss, _ = fit(cols, th0, link, X, y); s = score(rss, N, len(z), {}, lp[list(S)].sum())
            key = (link, tuple(sorted(map(str, cols))))
            if np.isfinite(s) and (key not in best or s > best[key]["score"]):
                best[key] = dict(cols=cols, link=link, z=z, se=se, fixed={}, score=s, lp=lp[list(S)].sum())
        for d in sorted(best.values(), key=lambda d: -d["score"])[:nsnap]:
            for fx in snaps(d["z"], d["se"]):
                if not fx: out.append(d); continue
                z, se, rss, _ = fit(d["cols"], None, link, X, y, fx, z0=d["z"])
                s = score(rss, N, len(z) - len(fx), fx, d["lp"])
                if np.isfinite(s): out.append(dict(d, z=z, se=se, fixed=fx, score=s))
        out += [d for d in sorted(best.values(), key=lambda d: -d["score"])[nsnap:]]; out.sort(key=lambda d: -d["score"])
    uniq = {}  # the two log passes can find the same formula: keep one copy
    for d in out: uniq.setdefault((d["link"], tuple(sorted(map(str, d["cols"]))), tuple(sorted(d["fixed"].items()))), d)
    out = sorted(uniq.values(), key=lambda d: -d["score"]); w = np.exp(np.array([d["score"] for d in out]) - out[0]["score"]); w /= w.sum()
    for d, wi in zip(out, w): d["mass"] = wi
    return out

def formula(d):
    terms = " + ".join(f"{(str(d['fixed'][1 + j]) if 1 + j in d['fixed'] else f'{d['z'][1 + j]:.4g}')}*{showcol(c)}" for j, c in enumerate(d["cols"]))
    th = d["z"][1 + len(d["cols"]):]
    s = f"{d['z'][0]:.4g} + {terms}"; s = f"exp({s})" if d["link"] == "log" else s
    return s + (f"  [c = {', '.join(f'{t:.4g}' for t in th)}]" if len(th) else "")

def refit(d, X, f):  # free constants refit to the noiseless target f (snapped values kept): (mu, min term size)
    z, _, _, _ = fit(d["cols"], None, d["link"], X, f, d["fixed"], z0=d["z"], tol=1e-15); mu = mean(d["cols"], z, d["link"], X)
    k = 1 + len(d["cols"]); sizes = []
    for j, col in enumerate(d["cols"]):
        n = ncol(col); sizes.append(abs(z[1 + j]) * np.std(evcol(col, X, z[k:k + n]).real) / np.std(f)); k += n
    return mu, min(sizes), z

def coef_posterior(d, X, y, Xg, fg, nuts_steps=(500, 1000), seed=0):
    """Posterior over all coefficients of the top structure (snaps released). Laplace (Gauss-Newton; = conjugate
    Gaussian posterior for the identity link) when the structure has no nonlinear constants, else NumPyro NUTS.
    The 'true' coefficients are the same structure refit to the noiseless target f(Xg)."""
    z, se, rss, (cov, free) = fit(d["cols"], None, d["link"], X, y, {}, z0=d["z"])
    zt = fit(d["cols"], None, d["link"], Xg, fg, {}, z0=z, tol=1e-15)[0]
    nth = len(z) - 1 - len(d["cols"])
    if nth == 0:
        lo, hi, how = z - 1.645 * se, z + 1.645 * se, "laplace"; med = z
    else:
        import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS, init_to_value
        jax.config.update("jax_enable_x64", True); Xj, yj = jnp.asarray(X), jnp.asarray(y)
        def model():
            zz = numpyro.sample("z", dist.Normal(0, 1e3 * (1 + jnp.abs(jnp.asarray(z)))))
            eta = unpack(d["cols"], zz, d["link"], Xj, jnp)
            mu = jnp.exp(jnp.clip(eta, -700, 700)) if d["link"] == "log" else eta
            numpyro.sample("y", dist.Normal(mu, numpyro.sample("s", dist.HalfNormal(np.std(y)))), obs=yj)
        mc = MCMC(NUTS(model, init_strategy=init_to_value(values=dict(z=jnp.asarray(z), s=np.sqrt(rss / len(y))))),
                  num_warmup=nuts_steps[0], num_samples=nuts_steps[1], progress_bar=False)
        mc.run(jax.random.PRNGKey(seed)); sm = np.asarray(mc.get_samples()["z"])
        lo, med, hi = np.percentile(sm, [5, 50, 95], 0); how = "nuts"
    return dict(how=how, mle=z.tolist(), q05=lo.tolist(), q50=np.asarray(med).tolist(), q95=hi.tolist(), true=zt.tolist(),
                covered=[bool(l <= t <= h) for l, t, h in zip(lo, zt, hi)],
                rel_err=float(np.max((np.abs(z - zt) / np.abs(zt))[np.abs(zt) > 1e-6])))  # params whose true value is ~0 skipped

# ---- Part 1: how redundant is pure EML? distinct functions among all trees of depth <= d ----
def redundancy(p, D, digits=(8, 11)):
    """Fingerprint = values at 8 transcendental points (complex, principal log). exact key: complex log of the value,
    rounded (relative precision); affine key: (v - v0)/(v1 - v0) rounded. Overflowing trees counted separately."""
    t = np.array([0.6180339887, 1.3247179572, 2.2360679775, 0.4142135624, 1.7320508076, 0.8862269255, 1.3591409142, 1.4142135624])
    pts = t[:, None] if p == 1 else np.c_[t, np.roll(t, 3)]
    leaves = np.r_[np.ones((1, len(t))), pts.T] + 0j; S = leaves
    for d in range(1, D + 1):
        with np.errstate(all="ignore"): S = np.r_[leaves, (np.exp(S[:, None]) - np.log(S[None])).reshape(-1, len(t))]
        fin = np.isfinite(S).all(1); F = S[fin]
        for dg in digits:
            with np.errstate(all="ignore"):
                ex = np.round(np.log(F), dg); ex.real[~np.isfinite(ex.real)] = -999
                dd = F - F[:, :1]; m = dd[:, 1:2]; const = np.abs(dd).max(1) < 1e-10 * (1 + np.abs(F).max(1))
                af = np.round(dd / np.where(const[:, None], 1, m), dg)
            real = ~const & (np.abs(F.imag).max(1) <= 1e-9 * (1 + np.abs(F.real).max(1)))
            u = lambda Z: np.unique(np.c_[Z.real, Z.imag], axis=0).shape[0]
            nex, naf = u(ex), u(af[~const & np.isfinite(af).all(1)]) + 1
            yield dict(p=p, depth=d, trees=len(S), finite=int(fin.sum()), digits=dg, distinct=nex, distinct_affine=naf,
                       real_nonconst=int(real.sum()), distinct_affine_real=u(af[real & np.isfinite(af).all(1)]),
                       ratio=round(len(S) / nex, 2), ratio_finite=round(fin.sum() / nex, 2), ratio_affine=round(fin.sum() / naf, 2),
                       next_depth_trees=len(S) ** 2, next_depth_pruned=nex ** 2)

if __name__ == "__main__":
    if sys.argv[1] == "redundancy":
        for p, D in ((1, 4), (2, 3)):
            for r in redundancy(p, D): print(json.dumps(r), flush=True)
    elif sys.argv[1] == "table":
        print("| macro | EML K | EML depth | Solomonoff bits of expansion (p=1) | chosen bits |\n|---|---|---|---|---|")
        for m, K, d, sb, b in macro_table(): print(f"| {m} | {K} | {d} | {sb:.0f} | {b} |")
