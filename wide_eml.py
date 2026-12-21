"""Wide multivariable Bayesian EML regression: one sparse linear layer over a library of EML trees.
  E[y] = linkinv(a + sum_k b_k z_k T_k(x)),  link in {id, log}  (log link = an exp = eml(., 1) output node)
T_k: every distinct pure-EML tree of depth <= D over leaves 1, x_1..x_p (deduped up to a + c*T by a numerical
fingerprint, real and finite on the data), plus optional weighted-EML units exp(sum_j c_j ln x_j) = prod x_j^c_j
(<= `mono` variables, c_j in EXPS). Prior: z_k ~ Bernoulli(rho * 2^-bits_k / Z) (width ~ Poisson(rho), cheaper
trees first); b_k free real (cost = -log Gaussian evidence ratio, b ~ N(0, sd(y)/sd(T_k))) or a small rational (cost = rat_bits).
Candidate sets come from beam enumeration (`screen`) or relaxed-Bernoulli SVI (`svi_sets`); either way each
candidate (set, link, rational snapping of b) is scored exactly: profiled Gaussian evidence + log prior."""
import itertools, numpy as np, jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist, sympy as sp
from fractions import Fraction
from scipy.optimize import least_squares
from numpyro.infer import SVI, Trace_ELBO, autoguide
jax.config.update("jax_enable_x64", True)
EXPS = [-3, -2, -1.5, -1, -.5, .5, 1, 1.5, 2, 3]
JOINT_EVIDENCE = False  # pde_ode.py sets True; False keeps the published wide-benchmark numbers reproducible
rat_bits = lambda r: 1 + 2 * np.log2(abs(Fraction(r).numerator) + 1) + 2 * np.log2(Fraction(r).denominator)

def ceml(l, r):
    with np.errstate(all="ignore"):
        return np.exp(np.clip(l.real, -300, 300) + 1j * l.imag) - np.log(r)

def ev(t, X):  # tree = int leaf (0 -> 1, j -> x_j) | (left, right) | ('m', ((j, c), ...)) monomial unit
    if isinstance(t, int): return (np.ones(len(X)) if t == 0 else X[:, t - 1]) + 0j
    if t[0] == 'm': return np.prod([X[:, j - 1] ** c for j, c in t[1]], 0) + 0j
    return ceml(ev(t[0], X), ev(t[1], X))

def dedupe(T, V, B, key):  # keep the cheapest tree per fingerprint key; drop non-finite
    keep = {}
    for i in np.argsort(B, kind="stable"):
        if np.isfinite(V[i]).all() and np.abs(V[i]).max() < 1e12: keep.setdefault(key(V[i]), i)
    i = sorted(keep.values()); return [T[k] for k in i], V[i], B[i]

def affine_key(v):  # class of v up to a + c v (complex c), None if constant
    v = v - v.mean(); m = v[np.argmax(np.abs(v))]
    return None if abs(m) < 1e-9 else tuple(np.round(v / m, 7))

def library(X, D=2, mono=3, seed=0):
    N, p = X.shape; lb = 1 + np.log2(p + 1)  # bits of a leaf (flag + symbol)
    P = np.concatenate([X, np.random.default_rng(seed).uniform(X.min(0), X.max(0), (16, p))])  # data + fingerprint pts
    exact = lambda v: tuple(np.round(v[N:] / (1 + np.abs(v[N:])), 8))
    LT, LV, LB = list(range(p + 1)), np.array([ev(j, P) for j in range(p + 1)]), np.full(p + 1, lb)
    T, V, B = [], np.zeros((0, len(P)), complex), np.zeros(0)
    for d in range(D):  # all trees of depth <= d + 1 (children deduped exactly by value)
        oT, oV, oB = LT + T, np.concatenate([LV, V]), np.r_[LB, B]
        T, V, B = dedupe([(a, b) for a in oT for b in oT], ceml(oV[:, None], oV[None]).reshape(-1, len(P)),
                         (1 + oB[:, None] + oB[None]).ravel(), exact)
    for s in range(1, mono + 1):  # unit eml(sum_j c_j eml(1, x_j), 1), constant scale absorbed in b
        for S in itertools.combinations(range(1, p + 1), s):
            for cs in itertools.product(EXPS, repeat=s):
                t = ('m', tuple(zip(S, cs))); T.append(t); V = np.r_[V, ev(t, P)[None]]
                B = np.r_[B, 1 + lb + sum(1 + 2 * lb + rat_bits(c) for c in cs)]
    real = np.abs(V[:, :N].imag).max(1) <= 1e-9 * (1 + np.abs(V[:, :N].real).max(1))
    T, V, B = dedupe([T[i] for i in np.flatnonzero(real)], V[real], B[real], affine_key)
    if T and affine_key(V[0]) is None: T, V, B = T[1:], V[1:], B[1:]  # (constant class)
    return dict(trees=T, bits=B, Phi=V[:, :N].real.T)

def log_prior(bits, rho=1.0):  # log [pi / (1 - pi)] per included column (the rest of the product is constant)
    pi = rho * 2.0 ** -(bits - bits.min()) / np.sum(2.0 ** -(bits - bits.min())); return np.log(pi / (1 - pi))

def transform(y, link, pilot=None):
    """Working response + weights for the cheap screen / SVI. log link: one IRLS step around a pilot fit mu
    (t = log mu + (y - mu) / mu, w = mu^2; default pilot = y), so y <= 0 points are handled."""
    if link == "id": return y, np.ones_like(y)
    mu = np.maximum(y if pilot is None else pilot, 0.02 * np.abs(y).max())
    return np.log(mu) + (y - mu) / mu * (pilot is not None), mu ** 2 / np.mean(mu ** 2)

def standardize(Phi, y, link, pilot=None):
    t, w = transform(y, link, pilot); sw = np.sqrt(w)
    A = sw[:, None] * (Phi - w @ Phi / w.sum()); A = A / np.linalg.norm(A, axis=0)
    return A, sw * (t - w @ t / w.sum())

def approx_scores(A, r0, lp, sets):  # BIC-like score of each set by weighted LS in working space
    N = len(r0); out = []
    for S in sets:
        Q = np.linalg.qr(A[:, list(S)])[0]; r = r0 - Q @ (Q.T @ r0)
        out.append(-N / 2 * np.log(r @ r / N + 1e-300) - len(S) / 2 * np.log(N) + lp[list(S)].sum())
    return np.array(out)

def screen(Phi, y, link, lp, B=200, smax=4, M=24, pilot=None):
    """All subsets (<= smax) of the M cheapest columns (exhaustive where the prior is high), all singles and ALL pairs
    (Gram matrix), then a beam: extend the best B sets of each size by the 20 best columns each."""
    A, r0 = standardize(Phi, y, link, pilot); N, K = A.shape; c = A.T @ r0; C = A.T @ A; yy = r0 @ r0
    with np.errstate(all="ignore"):
        ex2 = (c[:, None] ** 2 + c[None] ** 2 - 2 * c[:, None] * c[None] * C) / (1 - C ** 2)
    ex2[~np.isfinite(ex2) | (np.abs(C) > 1 - 1e-9)] = -np.inf
    sc2 = -N / 2 * np.log(np.maximum(yy - ex2, 1e-300) / N) - np.log(N) + lp[:, None] + lp[None]
    sc2[np.tril_indices(K)] = -np.inf
    sets = [(k,) for k in range(K)] + [tuple(ij) for ij in np.argwhere(sc2 >= np.sort(sc2.ravel())[-B])][:B]
    beam = sets[K:]
    for s in range(3, smax + 1):
        new = set()
        for S in beam:
            Q = np.linalg.qr(A[:, list(S)])[0]; r = r0 - Q @ (Q.T @ r0); R = A - Q @ (Q.T @ A)
            g = (R.T @ r) ** 2 / np.maximum((R ** 2).sum(0), 1e-12); g[list(S)] = -np.inf
            new |= {tuple(sorted(S + (k,))) for k in np.argsort(-(g / (r @ r) * N / 2 + lp))[:min(20, K - len(S))]}
        new = list(new); beam = [new[i] for i in np.argsort(-approx_scores(A, r0, lp, new))[:B]]; sets += beam
    return sets + [S for s in range(3, smax + 1) for S in itertools.combinations(sorted(np.argsort(lp)[::-1][:M]), s)]

def fit_free(F, y, link, fixed):
    """F: (N, s) columns; fixed: {i: rational b_i}. Fit intercept + free b by least squares (y scale).
    Returns mu, free coefficient values, their standard errors."""
    free = [i for i in range(F.shape[1]) if i not in fixed]; g = sum((float(v) * F[:, i] for i, v in fixed.items()), 0 * y)
    if link == "id":
        M = np.c_[np.ones_like(y), F[:, free]]; th = np.linalg.lstsq(M, y - g, rcond=None)[0]; mu = g + M @ th; J = M
    elif not free:
        e = np.exp(np.clip(g, -700, 700)); A = e @ y / (e @ e); return A * e, np.array([]), np.array([])
    else:
        t, w = transform(y, "log"); M = np.c_[np.ones_like(y), F[:, free]]
        th0 = np.linalg.lstsq(M * np.sqrt(w)[:, None], (t - g) * np.sqrt(w), rcond=None)[0]
        res = least_squares(lambda th: np.exp(np.clip(g + M @ th, -700, 700)) - y, th0, method="lm")
        th, J = res.x, res.jac; mu = res.fun + y
    s2 = np.sum((y - mu) ** 2) / len(y); ok = np.isfinite(J).all() and np.isfinite(s2)  # LM overflow -> se = inf
    cov = s2 * np.linalg.pinv(J.T @ J) if ok else np.full((J.shape[1],) * 2, np.inf)
    return mu, th[1:], np.sqrt(np.maximum(np.diag(cov)[1:], 1e-300))

def exact(S, link, Phi, y, lp, max_combo=81):
    """Score every rational snapping of the coefficients of set S: list of (score, fixed dict, mu)."""
    assert len(set(S)) == len(S), S
    F = Phi[:, list(S)]; N = len(y); M = np.c_[np.ones(N), (F - F.mean(0)) / F.std(0)]
    sv = np.linalg.svd(M, compute_uv=False)
    if sv[-1] < 1e-6 * sv[0]: return []  # (near) linearly dependent columns: same model as a smaller set
    _, b, se = fit_free(F, y, link, {})
    near = lambda bi, si: sorted({Fraction(round(bi * q), q) for q in (1, 2, 3, 4) if round(bi * q) and
                                  abs(round(bi * q) / q - bi) < max(4 * si, .02 * abs(bi))}, key=lambda r: abs(r - bi))
    opts = [near(bi, si)[:2] + [None] for bi, si in zip(b, se)]  # 2 nearest simple rationals, or free
    out = []
    for combo in itertools.islice(itertools.product(*opts), max_combo):
        fixed = {i: r for i, r in enumerate(combo) if r is not None}
        mu, bf, sf = fit_free(F, y, link, fixed); rss = np.sum((y - mu) ** 2)
        sk = np.std(transform(y, link)[0]) / np.std(F[:, [i for i in range(len(S)) if i not in fixed]], 0)  # prior sd of b
        cost = sum(rat_bits(r) for r in fixed.values()) * np.log(2) + np.sum(np.log1p(sk ** 2 / sf ** 2) / 2 + bf ** 2 / (2 * (sk ** 2 + sf ** 2)))
        if JOINT_EVIDENCE and len(bf):  # exact Gaussian evidence with the joint LS covariance C (the line above uses diag C,
            # which makes collinear extra columns cheap: they inflate the marginal sd's). log link: Gauss-Newton J = mu * [1, F]
            Mf = np.c_[np.ones(N), F[:, [i for i in range(len(S)) if i not in fixed]]] * (mu[:, None] if link == "log" else 1)
            C = rss / N * np.linalg.inv(Mf.T @ Mf)[1:, 1:]; Sk = np.diag(sk ** 2)
            cost = sum(rat_bits(r) for r in fixed.values()) * np.log(2) + np.linalg.slogdet(np.eye(len(bf)) + Sk @ np.linalg.inv(C))[1] / 2 \
                + bf @ np.linalg.solve(Sk + C, bf) / 2
        sc = -N / 2 * np.log(rss / N + 1e-300) - cost + lp[list(S)].sum() + np.log(.5)
        if np.isfinite(sc): out.append((sc, fixed, mu))
    return out

def svi_sets(Phi, y, link, lp, steps=2000, restarts=4, checkpoints=5, m=8, smax=4, u0=-2.0, seed=0, pilot=None):
    """Relaxed-Bernoulli gates u ~ Logistic(logit pi, 1), z = sigmoid(u / temp), b ~ N(0, 1) on standardized columns;
    AutoNormal guide (u init u0), temp annealed 1 -> 0.05. Snap: at every checkpoint take the m columns with the
    highest q(z_k = 1) and propose all their subsets of size <= smax (draws from q have too many active gates)."""
    A, r0 = map(jnp.asarray, standardize(Phi, y, link, pilot)); K = A.shape[1]; r0 = r0 / jnp.std(r0)
    def model(temp):
        z = jax.nn.sigmoid(numpyro.sample("u", dist.Logistic(jnp.asarray(lp), 1.0)) / temp)
        b = numpyro.sample("b", dist.Normal(0, 1).expand([K]))
        numpyro.sample("y", dist.Normal(A @ (z * b) * jnp.sqrt(len(r0)), numpyro.sample("s", dist.HalfNormal(1.0))), obs=r0)
    init = numpyro.infer.init_to_value(values={"u": jnp.full(K, u0), "b": jnp.zeros(K)})
    svi = SVI(model, autoguide.AutoNormal(model, init_loc_fn=init, init_scale=0.5), numpyro.optim.Adam(0.02), Trace_ELBO())
    temps = jnp.asarray(0.05 ** np.linspace(0, 1, steps)).reshape(checkpoints, -1)
    def run(key):
        def chunk(st, Ts):
            st, _ = jax.lax.scan(lambda s_, T: svi.update(s_, T), st, Ts); p = svi.get_params(st)
            return st, jax.scipy.stats.norm.cdf(p["u_auto_loc"] / p["u_auto_scale"])
        return jax.lax.scan(chunk, svi.init(key, 1.0), temps)[1]
    q = np.asarray(jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(seed), restarts))).reshape(-1, K)
    tops = {tuple(sorted(np.argsort(-qi)[:m])) for qi in q}
    return list({S for t in tops for s in range(1, smax + 1) for S in itertools.combinations(t, s)})

def posterior(X, y, lib, method="enum", top=60, links=("id", "log"), **kw):
    """Candidates per link -> cheap screen score -> top `top` exactly scored with rational snapping -> normalized."""
    lp, Phi, out, n_cand = log_prior(lib["bits"]), lib["Phi"], [], 0
    for link in links:
        pilot = out[0]["mu"] if out else None  # links in order id, log: the best identity-link fit is the IRLS pilot
        sets = (screen if method == "enum" else svi_sets)(Phi, y, link, lp, pilot=pilot, **kw)
        A, r0 = standardize(Phi, y, link, pilot); sc = approx_scores(A, r0, lp, sets); n_cand += len(sets)
        best = {tuple(sorted(T)) for i in np.argsort(-sc)[:top] for r in range(1, len(sets[i]) + 1)
                for T in itertools.combinations(sets[i], r)}  # top sets and all their subsets (nested models)
        out += [dict(S=S, link=link, fixed=f, score=s, mu=mu) for S in best for s, f, mu in exact(S, link, Phi, y, lp)]
        out.sort(key=lambda d: -d["score"])
    out.sort(key=lambda d: -d["score"]); w = np.exp(np.array([d["score"] for d in out]) - out[0]["score"])
    fm = {}  # function-level mass: sum over formulas with the same fitted function (the Solomonoff sum over programs)
    for d, wi in zip(out, w / w.sum()):
        d["mass"], d["fkey"] = wi, tuple(np.round(d["mu"] / np.abs(d["mu"]).max(), 6)); fm[d["fkey"]] = fm.get(d["fkey"], 0) + wi
    for d in out: d["fmass"] = fm[d["fkey"]]
    return out, n_cand

def refit(entry, lib, X, f):  # free constants refit to target f at points X (rationals fixed); (mu, min term size)
    F = np.stack([ev(lib["trees"][k], X).real for k in entry["S"]], 1); mu, b, _ = fit_free(F, f, entry["link"], entry["fixed"])
    free = [i for i in range(F.shape[1]) if i not in entry["fixed"]]
    return mu, np.min(np.abs(b) * np.std(F[:, free], 0), initial=np.inf) / np.std(f)

def to_sympy(entry, lib, p):
    xs = sp.symbols(f"x1:{p + 1}", positive=True)
    def tr(t):
        if isinstance(t, int): return 1 if t == 0 else xs[t - 1]
        if t[0] == 'm': return sp.Mul(*[xs[j - 1] ** sp.nsimplify(c) for j, c in t[1]])
        return sp.exp(tr(t[0])) - sp.log(tr(t[1]))
    cs = [sp.Rational(entry["fixed"][i].numerator, entry["fixed"][i].denominator) if i in entry["fixed"]
          else sp.Symbol(f"c{i}") for i in range(len(entry["S"]))]
    eta = sp.Symbol("a") + sum(c * tr(lib["trees"][k]) for c, k in zip(cs, entry["S"]))
    return sp.simplify(sp.exp(eta) if entry["link"] == "log" else eta)
