"""Auto feature engineering: y ~ family(linkinv(a + sum_{j in L} b_j B_j(x) + sum_{s in S} g_s phi_s(x))), |S| <= 2.
Block B_j = x_j (identity or log link) or ln x_j (log link: power laws from depth-1 eml(1, x) terms); all 2^p block subsets are
enumerated (beta-binomial(1,1) prior). Special EML terms phi_s cost bits: kind code + weighted-EML depth + constant code + variable
choice (`bits_table()`). Evidence: exact profile likelihood (identity) or its Laplace / IRLS pseudo-data expansion at the MLE of
(full block + S) (log links), with a joint unit-information Occam factor (k/2) log(1+N) (SHRINK=True: full Zellner g-prior).
Search: all |S| <= 2 screened with the full block; the top T sets (+ subsets) scored over all block subsets, exp rates c refined by
1-D optimisation per block subset; 1-swap/add/delete polish. ln-coefficients under the log link are snapped to rationals (offset
ln(size) -> 1, gravity exponents 1, 1, -2); free ones then get a U(-4, 4) prior (Laplace) instead of the unit-information one."""
import itertools, time, numpy as np
from fractions import Fraction
from math import comb, lgamma, log
from scipy.optimize import minimize_scalar

rat_bits = lambda r: 1 + 2 * np.log2(abs(Fraction(r).numerator) + 1) + 2 * np.log2(Fraction(r).denominator)
lbin = lambda n, k: lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
DEPTH = dict(ln=1, exp=1, pow=2, prod=2, ratio=2, gauss=3)  # weighted-EML depth; 1-only depths in notes/depth_table.md
SHRINK = False
EXP_DISC = 0.  # bits subtracted from every exp special's price
C_GRID, P_GRID, L2 = (-2, -1, -.5, .5, 1, 2), (-2, -1, -.5, .5, 1.5, 2, 3), log(2)
def library(X):
    N, p = X.shape; pos = [j for j in range(p) if X[:, j].min() > 0]; L = []
    add = lambda k, v, c, b: L.append(dict(kind=k, v=v, c=c, bits=np.log2(6) + DEPTH[k] + b))
    for j in range(p):
        for c in C_GRID: add("exp", (j,), c, np.log2(p) + 1 + .5 * np.log2(N) - EXP_DISC)  # free float c: flag + BIC (not a prefix code)
        add("gauss", (j,), None, np.log2(p) + rat_bits(-1) + rat_bits(2))      # exp(-1 * x^2)
    for j in pos:
        add("ln", (j,), None, np.log2(p)); [add("pow", (j,), q, np.log2(p) + rat_bits(q)) for q in P_GRID]
    for i, j in itertools.combinations(range(p), 2): add("prod", (i, j), None, np.log2(comb(p, 2)) + 2 * rat_bits(1))
    for i, j in itertools.permutations(pos, 2): add("ratio", (i, j), None, np.log2(p * (p - 1)) + rat_bits(1) + rat_bits(-1))
    kraft = sum(2.0 ** -s["bits"] for s in L if s["kind"] != "exp"); assert kraft <= 1, kraft
    return L
def phi(s, X, c=None):
    c, x = (s["c"] if c is None else c), X[:, list(s["v"])]
    return dict(x=lambda: x[:, 0], ln=lambda: np.log(x[:, 0]), exp=lambda: np.exp(c * x[:, 0]), pow=lambda: x[:, 0] ** c,
                prod=lambda: x[:, 0] * x[:, 1], ratio=lambda: x[:, 0] / x[:, 1], gauss=lambda: np.exp(-x[:, 0] ** 2))[s["kind"]]()
def key(s):
    v = [f"x{j + 1}" for j in s["v"]]
    return dict(x=v[0], ln=f"ln {v[0]}", exp=f"exp(c·{v[0]})", pow=f"{v[0]}^{Fraction(s['c']) if s['c'] is not None else ''}",
                prod="·".join(v), ratio="/".join(v), gauss=f"exp(-{v[0]}²)")[s["kind"]]
def irls(M, y, fam, link, off=0., it=100):
    """MLE of y ~ fam(linkinv(off + M b)): LS (identity), Gauss-Newton (gaussian/log), Fisher scoring (poisson); step halving."""
    if link == "id": b = np.linalg.lstsq(M, y - off, rcond=None)[0]
    else:
        mu_ = lambda b: np.exp(np.clip(off + M @ b, -50, 50)); pw = 2 if fam == "gaussian" else 1
        dev = lambda b: np.sum((y - mu_(b)) ** 2) if fam == "gaussian" else 2 * np.sum(mu_(b) - y * np.log(mu_(b)))
        b = np.linalg.lstsq(M, np.log(np.maximum(y, .5 if fam == "poisson" else .05 * y.max())) - off, rcond=None)[0]
        for _ in range(it):
            mu = mu_(b); sw = mu ** (pw / 2); new = np.linalg.lstsq(M * sw[:, None], (M @ b + (y - mu) / mu) * sw, rcond=None)[0]
            for _ in range(40):
                if dev(new) <= dev(b) + 1e-12 * abs(dev(b)): break
                new = (b + new) / 2
            done = abs(dev(b) - dev(new)) < 1e-11 * (1 + abs(dev(new))); b = new
            if done: break
    eta = off + M @ b; mu = eta if link == "id" else np.exp(np.clip(eta, -50, 50)); assert np.isfinite(b).all()
    return b, eta, mu, (np.ones_like(y) if link == "id" else mu ** (2 if fam == "gaussian" else 1))
def context(Fexp, Fev, y, fam, link, off=0.):
    """Expand at the MLE of [1, Fexp]; whitened, intercept-projected pseudo-data for columns Fev = [Fexp, extra]."""
    b, eta, mu, w = irls(np.c_[np.ones(len(y)), Fexp], y, fam, link, off); sw = np.sqrt(w)
    Q = sw[:, None] * np.c_[eta - off + (y - mu) / (mu if link == "log" else 1), Fev]; Q -= np.outer(sw, sw @ Q) / (sw @ sw)
    nr = np.linalg.norm(Q[:, 1:], axis=0); n0 = np.linalg.norm(sw[:, None] * Fev, axis=0); A = Q[:, 1:] / np.where(nr > 0, nr, 1); r = Q[:, 0]
    st = dict(G=A.T @ A + 1e-10 * np.eye(A.shape[1]), c=A.T @ r, T=r @ r, vv=sw @ sw, N=len(y), fam=fam, ok=nr > 1e-7 * n0,
              ll=np.sum(y * np.log(mu) - mu - [lgamma(v + 1) for v in y]) if fam == "poisson" else 0.)
    st["R0"] = rss(st, np.arange(Fexp.shape[1])[None])[0]; return st
def rss(st, S):  # pseudo-data residual sum of squares for every column set (row) of S
    if S.shape[1] == 0: return np.full(len(S), st["T"])
    b = np.linalg.solve(st["G"][S[:, :, None], S[:, None]], st["c"][S][..., None])[..., 0]
    return np.maximum(st["T"] - np.einsum("mi,mi->m", st["c"][S], b), 1e-12 * st["T"])
def lev(st, R, k):
    """log evidence up to common constants. SHRINK: Zellner g-prior, g = N (shrinkage term ~ SNR^2 depends on the link's null
    model). Default: its g -> inf limit for the shrinkage with the Occam factor (k/2) log(1+g) kept (unit-information / BIC)."""
    N, g = st["N"], st["N"]
    if st["fam"] == "gaussian":
        return (-log(st["vv"]) / 2 + (N - 1 - k) / 2 * log(1 + g) - (N - 1) / 2 * np.log(st["T"] + g * R)) if SHRINK else -k / 2 * log(1 + g) - (N - 1) / 2 * np.log(R)
    return st["ll"] - (R - st["R0"]) / 2 - k / 2 * log(1 + g) - SHRINK * ((st["T"] - R) / (2 * (1 + g)) + log(st["vv"]) / 2)
def lp_S(ss, kmax=2):  # code: a continue bit per term + the term's bits, a stop bit unless |S| = kmax; unordered
    return -L2 * (sum(s["bits"] for s in ss) + len(ss) + (len(ss) < kmax)) + lgamma(len(ss) + 1)
def design(m, X):
    F = [phi(s, X) for s in m["feats"]]; off = sum((float(m["fixed"][i]) * F[i] for i in m["fixed"]), 0 * X[:, 0])
    return np.stack([np.ones(len(X))] + [F[i] for i in range(len(F)) if i not in m["fixed"]], 1), off
def predict(m, X): eta = design(m, X)[1] + design(m, X)[0] @ m["b"]; return eta if m["link"] == "id" else np.exp(np.clip(eta, -50, 50))
def fit(X, y, fam="gaussian", T=20, polish=3, kmax=2, top=20):
    t0, (N, p), lib, models = time.time(), X.shape, library(X), []
    SUB = [np.array(list(itertools.combinations(range(p), k)), int).reshape(comb(p, k), k) for k in range(p + 1)]
    combos = [("id", "x")] * (fam == "gaussian") + [("log", "x"), ("log", "ln")] * bool(fam == "poisson" or y.mean() > 0)  # (gaussian: some y <= 0 is fine)
    for link, blk in [c for c in combos if c[1] == "x" or X.min() > 0]:
        B = [dict(kind=blk, v=(j,), c=None, bits=0.) for j in range(p)]; Fb = np.stack([phi(s, X) for s in B], 1)
        Lb = [s for s in lib if not (blk == "ln" and s["kind"] == "ln") and np.abs(phi(s, X)).max() < 1e8]; Fl = np.stack([phi(s, X) for s in Lb], 1); K = len(Lb)
        nsnap = lambda ss: (blk == "ln", sum(s["kind"] == "ln" for s in ss) * (link == "log"))  # snap-eligible: ln coefs, log link
        def context_S(ss, full=True, Lsel=None):
            Fs = np.stack([phi(s, X) for s in ss] + [np.zeros(N)], 1)[:, :-1]; Fbl = Fb if Lsel is None else Fb[:, list(Lsel)]
            return context(np.c_[Fbl, Fs], np.c_[Fbl, Fs, Fl][:, :Fbl.shape[1] + len(ss) + K * full], y, fam, link)
        done = {}
        def evaluate(S):
            kS, var = len(S), []
            def scored(Lsel):  # refine exp rates c with block subset Lsel (None = full block), then score all 2^p block subsets
                ss = [dict(Lb[i]) for i in S]
                for s, i in [(s, i) for s, i in zip(ss, S) if s["kind"] == "exp"]:
                    f = lambda c: -(lambda st: lev(st, st["R0"], st["G"].shape[0]))(context_S([dict(t, c=c) if t is s else t for t in ss], False, Lsel))
                    s["c"] = minimize_scalar(f, bounds=sorted((Lb[i]["c"] / 4, Lb[i]["c"] * 2.5)), method="bounded", options=dict(xatol=1e-5)).x
                st = context_S(ss)
                return st, ss, [lev(st, rss(st, np.c_[Ls, np.tile(p + np.arange(kS), (len(Ls), 1))]), len(Ls[0]) + kS) - log(p + 1) - lbin(p, Ls.shape[1])
                                + lp_S(ss, kmax) - L2 * (Ls.shape[1] * nsnap(ss)[0] + nsnap(ss)[1]) for Ls in SUB]
            var.append(scored(None)); st, ss, sc = var[0]
            if not st["ok"][p:p + kS].all(): return
            if any(s["kind"] == "exp" for s in ss):  # c depends on the block subset: profile it over the 3 best subsets' own optima
                flat = np.concatenate(sc); rows = [tuple(Ls) for Ls in SUB for Ls in Ls]
                var += [scored(L) for L in {()} | {rows[i] for i in np.argsort(-flat)[:3]}]  # + S alone
                pick = [np.argmax([v[2][g] for v in var], 0) for g in range(len(SUB))]
            else: pick = [np.zeros(len(Ls), int) for Ls in SUB]
            sc = [np.array([var[k][2][g][i] for i, k in enumerate(pick[g])]) for g in range(len(SUB))]
            dk = tuple(sorted((key(s), round(s["c"] or 0, 2)) for s in ss))
            if dk in done: return
            done[dk] = (st, ss, S, max(v.max() for v in sc))
            models.extend(dict(lp=v, link=link, blk=blk, feats=[B[j] for j in L] + var[k][1], fixed={}) for Ls, vs, ks in zip(SUB, sc, pick) for L, v, k in zip(Ls, vs, ks))
        st0 = context(Fb, np.c_[Fb, Fl], y, fam, link)
        allS = [()] + [(i,) for i in range(K)] + list(itertools.combinations(range(K), 2))[:comb(K, 2) * (kmax == 2)]; sc = []
        for k in range(kmax + 1):  # screen: full block + each candidate S (batched by |S|)
            C = np.array([S for S in allS if len(S) == k], int).reshape(sum(len(S) == k for S in allS), k); I = np.c_[np.tile(np.arange(p), (len(C), 1)), p + C]
            sc.append(np.where(st0["ok"][I].all(1), lev(st0, rss(st0, I), I.shape[1]), -np.inf))
        sc = np.concatenate(sc) + np.array([lp_S([Lb[i] for i in S], kmax) for S in allS])
        strat = [max((i for i in range(K) if Lb[i]["kind"] == "exp" and Lb[i]["v"] == (j,)), key=lambda i: sc[1 + i], default=None) for j in range(p)]  # best grid rate per variable (rates are refined in evaluate)
        cand = {allS[i] for i in np.argsort(-sc)[:T]} | {(i,) for i in strat if i is not None}  # stratified: no exp variable is lost to the screen's noisy ranking
        for S in {T_ for S_ in cand for r in range(len(S_) + 1) for T_ in itertools.combinations(S_, r)}: evaluate(S)  # + subsets
        for _ in range(3):  # 1-swap polish around the best `polish` sets (screened in their own expansion)
            n0 = len(done)
            for st, ss, S, _ in sorted(done.values(), key=lambda d: -d[3])[:polish]:
                new = [tuple(sorted(S[:i] + S[i + 1:] + (j,))) for i in range(len(S)) for j in range(K)] + [tuple(sorted(S + (j,))) for j in range(K) if len(S) < kmax]
                new = [t for t in set(new) if len(set(t)) == len(t)]; [evaluate(S[:i] + S[i + 1:]) for i in range(len(S))]  # deletions
                ix = [np.r_[np.arange(p), [p + S.index(j) if j in S else p + len(S) + j for j in t]].astype(int) for t in new]
                v = [lev(st, rss(st, i[None]), len(i))[0] if st["ok"][i].all() else -np.inf for i in ix] + np.array([lp_S([Lb[j] for j in t], kmax) for t in new])
                for i in np.argsort(v)[::-1][:3]: evaluate(new[i])
            if len(done) == n0: break
    lps = np.array([m["lp"] for m in models]); order = np.argsort(-lps)
    occ = lambda m, el: sum(.5 * log(1 + N) - log(8 / (2.5066 * m["sd"][i + 1])) for i in el if i not in m["fixed"])  # U(-4,4) vs unit-info
    for m in [models[i] for i in order[:10]]:  # rational snapping of ln coefficients under the log link
        el = [i for i, s in enumerate(m["feats"]) if m["link"] == "log" and s["kind"] == "ln"]
        if not el: continue
        refit(m, X, y, fam); b, sd = m["coef"][1:], m["sd"][1:]; m["lp"] += occ(m, el); nb = sum(s["kind"] == m["blk"] for s in m["feats"])
        opts = [sorted({Fraction(round(b[i] * q), q) for q in (1, 2, 3, 4) if round(b[i] * q) and abs(round(b[i] * q) / q - b[i]) < 3 * sd[i]},
                       key=lambda r: abs(r - b[i]))[:2] + [None] for i in el]
        for combo in [c for c in itertools.product(*opts) if any(r is not None for r in c)][:27]:
            mm = refit(dict(m, fixed={i: r for i, r in zip(el, combo) if r is not None}), X, y, fam); M, off = design(mm, X)
            st = context(M[:, 1:], M[:, 1:], y, fam, m["link"], off)
            models.append(dict(mm, lp=lev(st, st["R0"], M.shape[1] - 1) - log(p + 1) - lbin(p, nb) + lp_S(m["feats"][nb:], kmax) + occ(mm, el)
                               - L2 * (len(el) + sum(rat_bits(r) for r in mm["fixed"].values()))))
    lps = np.array([m["lp"] for m in models]); w = np.exp(lps - lps.max()); w /= w.sum(); pip, lk = {}, {}
    for m, wi in zip(models, w):
        m["mass"] = wi; lk[m["link"] + "/" + m["blk"]] = lk.get(m["link"] + "/" + m["blk"], 0) + wi
        for k_ in {key(s) for s in m["feats"]}: pip[k_] = pip.get(k_, 0) + wi
    out = [refit(models[i], X, y, fam) for i in np.argsort(-lps)[:top]]; fm = {}
    for m in out: m["fkey"] = tuple(np.round(m["mu"] / np.abs(m["mu"]).max(), 5)); fm[m["fkey"]] = fm.get(m["fkey"], 0) + m["mass"]
    for m in out: m["fmass"], m["keys"] = fm[m["fkey"]], [key(s) for s in m["feats"]]
    return dict(models=out, pip=pip, link=lk, n_models=len(models), secs=time.time() - t0, all=models)
def refit(m, X, y, fam):  # exact MLE of one model; coefficient sd from the inverse Fisher information (fixed ones: sd 0)
    M, off = design(m, X); b, eta, mu, w = irls(M, y, fam, m["link"], off)
    disp = np.mean((y - mu) ** 2) if fam == "gaussian" else 1.; sd = np.sqrt(np.diag(disp * np.linalg.pinv((M * w[:, None]).T @ M)))
    m.update(b=b, mu=mu); free = [i for i in range(len(m["feats"])) if i not in m["fixed"]]; cf, sdf = np.zeros(len(m["feats"]) + 1), np.zeros(len(m["feats"]) + 1)
    cf[[0] + [i + 1 for i in free]], sdf[[0] + [i + 1 for i in free]] = b, sd
    for i, r in m["fixed"].items(): cf[i + 1] = float(r)
    m["coef"], m["sd"] = cf, sdf; return m
def bits_table(p=10, N=1000):
    return sorted({(s["kind"], key(dict(s, v=(0, 1)[:len(s["v"])])), round(s["bits"], 2)) for s in library(np.ones((N, p)) + np.arange(p))}, key=lambda t: t[2])
def describe(m):
    t = [f"{m['coef'][0]:.3g}"] + [f"{'=' if i in m['fixed'] else ''}{m['coef'][i + 1]:.4g}±{m['sd'][i + 1]:.2g}·{k}" + (f"[c={s['c']:.3f}]" if s["kind"] == "exp" else "")
                                   for i, (k, s) in enumerate(zip(m["keys"], m["feats"]))]
    return ("exp(" if m["link"] == "log" else "(") + " + ".join(t) + ")"
