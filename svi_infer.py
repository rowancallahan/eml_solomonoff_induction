"""Fit svi_model.py by SVI, snap the relaxed gates to discrete networks, score each network exactly."""
import functools, jax, scipy.stats as st, scipy.optimize as opt, jax.numpy as jnp, numpy as np, sympy as sp, numpyro
from numpyro.infer import SVI, Trace_ELBO, autoguide
from svi_model import model, forward


@functools.lru_cache
def compiled(D, K, family, restarts, steps, checkpoints, alpha=1.0, lr=0.02, t_hi=1.0, t_lo=0.02):
    kw = dict(D=D, K=K, family=family, alpha=alpha)
    s = np.clip(np.linspace(-1, 1, steps), 0, 1)                    # flat for half the run, then anneal
    temps = jnp.asarray(t_hi * (t_lo / t_hi) ** s ** 2).reshape(checkpoints, -1)

    def run(key, X, y):  # fresh SVI per trace: SVI caches traced state on itself
        svi = SVI(model, autoguide.AutoNormal(model, init_scale=2.0), numpyro.optim.Adam(lr), Trace_ELBO())
        def chunk(st, Ts):
            st, _ = jax.lax.scan(lambda st, T: svi.update(st, X, y, temp=T, **kw), st, Ts)
            return st, svi.get_params(st)
        return jax.lax.scan(chunk, svi.init(key, X, y, temp=t_hi, **kw), temps)[1]
    return jax.jit(jax.vmap(run, (0, None, None)))


def snap(params, D, K, n=64, seed=1):
    """n draws u ~ q from every saved guide (restart x checkpoint): gates u > 0, leaf = argmax. Unique nets."""
    rng, P = np.random.default_rng(seed), {}
    for k in {k[:-9] for k in params if k.endswith("_auto_loc")} - {"v", "w", "b", "a", "phi"}:
        loc, sd = (np.asarray(params[k + p]).reshape(-1, 1, *params[k + p].shape[2:]) for p in ("_auto_loc", "_auto_scale"))
        u = loc + sd * rng.standard_normal((loc.shape[0], n) + loc.shape[2:])
        P[k] = (u.argmax(-1) if k.startswith("leaf") else u > 0).reshape(-1, *u.shape[2:4])
    flat = np.concatenate([P["z"].reshape(len(P["z"]), -1)] + [P[f"g{d}"].reshape(len(P["z"]), -1) for d in range(D - 1)]
                          + [P[f"leaf{d}"].reshape(len(P["z"]), -1) for d in range(D)], 1)
    idx = np.unique(flat, axis=0, return_index=True)[1]
    return P["z"][idx].reshape(-1, K), [P[f"g{d}"][idx].astype(float) for d in range(D - 1)] + [None], \
        [P[f"leaf{d}"][idx] for d in range(D)]


def term_expr(gs, lv, k, syms, d=0, i=0):
    """Sympy expression and description length (bits) of term k's live subtree."""
    out = []
    for s in (2 * i, 2 * i + 1):
        if d < len(lv) - 1 and gs[d][k, s]:
            out.append(term_expr(gs, lv, k, syms, d + 1, s))
        else:
            out.append((syms[lv[d][k, s]], 1 + np.log2(len(syms))))
    return sp.exp(out[0][0]) - sp.log(out[1][0]), out[0][1] + out[1][1]


# family: (mean mu(eta), d eta / d mu, variance V(mu, disp), log-lik(y, mu, disp)); disp = sigma^2 | theta | shape
EXP = lambda e: np.exp(np.clip(e, -30, 30))
GAUSS = (lambda e: e, lambda m: 1.0, lambda m, d: d + 0 * m, lambda y, m, d: st.norm.logpdf(y, m, np.sqrt(d)))
FAM = {"gaussian": GAUSS, "studentT": GAUSS, "lognormal": GAUSS,  # StudentT is scored by its Gaussian profile
       "poisson": (EXP, lambda m: 1 / m, lambda m, d: m, lambda y, m, d: st.poisson.logpmf(y, m)),
       "bernoulli": (lambda e: 1 / (1 + np.exp(-e)), lambda m: 1 / (m * (1 - m)), lambda m, d: m * (1 - m),
                     lambda y, m, d: st.bernoulli.logpmf(y, m)),
       "negbin": (EXP, lambda m: 1 / m, lambda m, d: m + m ** 2 / d, lambda y, m, d: st.nbinom.logpmf(y, d, d / (d + m))),
       "gamma": (EXP, lambda m: 1 / m, lambda m, d: m ** 2 / d, lambda y, m, d: st.gamma.logpdf(y, d, scale=m / d))}


def loglik(family, y, eta, disp):
    mu = FAM[family][0](eta)
    return FAM[family][3](np.log(y) if family == "lognormal" else y, mu, disp).sum()


def glm_fit(A, y, family, iters=100):
    """IRLS (Fisher scoring with step halving) for coef; ML for the dispersion. Returns coef, cov, eta, disp, ll, ok."""
    mean, dlink, var, _ = FAM[family]
    yw = np.log(y) if family == "lognormal" else y                   # working response
    s = A.std(0); s[0] = 1.0                                          # column 0 = intercept; rescale for conditioning
    B, beta, disp = A / s, np.zeros(A.shape[1]), 1.0
    m = yw.mean()                                                     # start from the intercept-only fit
    beta[0] = np.log(m / (1 - m)) if family == "bernoulli" else np.log(m) if family in ("poisson", "negbin", "gamma") else m
    ll = lambda b, d: loglik(family, y, B @ b, d)
    cur, ok = -np.inf, False
    for _ in range(iters):
        eta = B @ beta; mu = mean(eta); g = dlink(mu)
        w = 1 / (var(mu, disp) * g ** 2)
        new = np.linalg.lstsq(B * np.sqrt(w)[:, None], (eta + (yw - mu) * g) * np.sqrt(w), rcond=None)[0]
        for _ in range(30):                                            # step halving keeps log-lik monotone
            if ll(new, disp) >= ll(beta, disp) - 1e-10: break
            new = (beta + new) / 2
        beta = new
        if family in ("gaussian", "studentT", "lognormal"):
            disp = max(np.mean((yw - B @ beta) ** 2), 1e-300)
        elif family in ("negbin", "gamma"):
            disp = np.exp(opt.minimize_scalar(lambda t: -ll(beta, np.exp(t)), bounds=(-10, 15), method="bounded").x)
        prev, cur = cur, ll(beta, disp)
        if abs(cur - prev) < 1e-9 * (1 + abs(cur)):
            ok = np.isfinite(cur); break
    mu = mean(B @ beta)
    cov = np.linalg.pinv((B.T * (1 / (var(mu, disp) * dlink(mu) ** 2))) @ B) / np.outer(s, s)   # inverse Fisher info
    return beta / s, cov, B @ beta, disp, cur, ok


def score(z, T, y, family):
    """One net: GLM fit of a, b on its live, distinct, real terms. log-lik - (k/2) ln N (BIC)."""
    live = [k for k in np.flatnonzero(z) if T[k].real.std() > 1e-9 and np.abs(T[k].imag).max() < 1e-8
            and np.abs(T[k].real).max() < 1e8]
    live = list({tuple(np.round((T[k].real - T[k].real.mean()) / T[k].real.std(), 6)): k for k in live}.values())
    A = np.column_stack([np.ones(len(y))] + [T[k].real for k in live])
    coef, cov, eta, disp, ll, ok = glm_fit(A, y, family)
    k = A.shape[1] + (family not in ("poisson", "bernoulli"))
    return dict(live=live, coef=coef, cov=cov, se=np.sqrt(np.diag(cov)), fit=eta, disp=disp, ll=ll, ok=ok,
                logp=ll - k / 2 * np.log(len(y)) if ok else -np.inf)   # non-converged fits drop out of the search


def score_nets(Z, G, LV, X, y, family):
    """Exact log score (+ 2^-bits prior) of a batch of hard nets: Z (M,K), G[d] (M,K,S_d), LV[d] (M,K,S_d)."""
    M, K, L = Z.shape[0], Z.shape[1], X.shape[1] + 1
    T = np.concatenate([np.asarray(forward([g[i:i + 512].reshape(-1, g.shape[-1]) for g in G[:-1]] + [None],   # chunks bound memory
                                           [np.eye(L)[l[i:i + 512].reshape(-1, l.shape[-1])] for l in LV], jnp.asarray(X)))
                        for i in range(0, M, 512)]).reshape(M, K, -1)
    syms = [sp.Integer(1)] + list(sp.symbols(f"x1:{L}", positive=True))
    out = []
    for m in range(M):
        r = score(Z[m], T[m], y, family)
        ex = [term_expr([g[m] for g in G[:-1]], [l[m] for l in LV], k, syms) for k in r["live"]]
        r["terms"], r["bits"] = [e for e, _ in ex], sum(b for _, b in ex)
        r["logp"] -= r["bits"] * np.log(2)
        r["net"] = (Z[m], [g[m] for g in G[:-1]] + [None], [l[m] for l in LV])
        out.append(r)
    return out


def neighbours(net, L):
    """All nets one move away: drop a term, or set one slot to a leaf (collapsing any subtree there)."""
    z, G, LV = net
    moves = [(z * (np.arange(len(z)) != k), G, LV) for k in np.flatnonzero(z)]
    for d, lv in enumerate(LV):
        for k, s, l in np.ndindex(*lv.shape, L):
            G2, LV2 = [g.copy() for g in G[:-1]] + [None], [x.copy() for x in LV]
            LV2[d][k, s] = l
            if d < len(LV) - 1:
                G2[d][k, s] = 0
            moves.append((z, G2, LV2))
    stack = lambda i: np.stack([m[i] for m in moves])
    return stack(0), [np.stack([m[1][d] for m in moves]) for d in range(len(LV) - 1)] + [None], \
        [np.stack([m[2][d] for m in moves]) for d in range(len(LV))]


def posterior(X, y, D=3, K=4, family="studentT", restarts=16, steps=2000, checkpoints=10, seed=0, alpha=1.0, polish=10):
    """Pool snapped nets, score exactly, hill-climb the top `polish` nets by single-slot moves,
    merge nets with identical fitted values into one function."""
    run = compiled(D, K, family, restarts, steps, checkpoints, alpha)
    params = run(jax.random.split(jax.random.PRNGKey(seed), restarts), jnp.asarray(X), jnp.asarray(y))
    scored = score_nets(*snap(params, D, K), X, y, family)
    for r in sorted(scored, key=lambda r: -r["logp"])[:polish]:
        while True:
            nb = score_nets(*neighbours(r["net"], X.shape[1] + 1), X, y, family)
            scored += nb
            best = max(nb, key=lambda q: q["logp"])
            if best["logp"] <= r["logp"] + 1e-9:
                break
            r = best
    res = {}
    for r in scored:
        key = tuple(np.round(r["fit"], 6))
        if key not in res or r["logp"] > res[key]["logp"]:
            res[key] = r
    out = sorted(res.values(), key=lambda r: -r["logp"])
    assert out[0]["ok"], "best net's GLM fit did not converge"
    w = np.exp(np.array([r["logp"] for r in out]) - out[0]["logp"])
    for r, wi in zip(out, w / w.sum()):
        r["w"] = wi
    return out
