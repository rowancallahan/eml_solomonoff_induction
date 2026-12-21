"""Heteroscedastic stress cell (notes/structure_mass.md, part 2): why v2's 90% coefficient intervals undercover, and a variance-function fix.
usage: python calib_hetero.py hetero [FLOOR]   (400 seeds per regime, true 5-input support = v2's MAP structure in the stress cell)
       python calib_hetero.py rule     (outliers+pos, p500_n50, seed 3: Normal vs LogNormal evidence, Jacobian check)
Data as stress.py `hetero`: x ~ N(0, 1), 5 inputs, |b| ~ U(.5, 2), intercept 1, y = f + sd z |f| / rms(f), sd = sd(f) / 10.
Intervals: ols = v2's (Laplace = OLS se, s^2 (X'X)^-1); gprior = exact g = N posterior (Student t); hc3 = sandwich (reference only);
var = Normal(mu, e^2a (c + mu^2)): log sd = a + ln(c + sq(mu)) / 2, one extra EML root with one free constant, MLE + Laplace (numerical Hessian)."""
import sys, json, numpy as np
from scipy.optimize import minimize
from scipy import stats
import graph_eml as G
Z, K, FLOOR = 1.645, 5, 0.  # FLOOR > 0: sd ∝ sqrt(f^2 + FLOOR rms(f)^2) (stress.py: 0, noise vanishes where f = 0)
VBITS = G.bits([("ln", ("sh", ("sq", ("x", 0))))], 1)  # code length of the variance root ln(c + sq(mu)) (mu as a 1-input leaf)

def data(N, seed, Nt=2000):
    r = np.random.default_rng(seed); b = np.r_[1, r.uniform(.5, 2, K) * r.choice([-1, 1], K)]; X, Xt = (np.c_[np.ones(n), r.standard_normal((n, K))] for n in (N, Nt))
    f, ft = X @ b, Xt @ b; sd, rms = f.std() / 10, np.sqrt(np.mean(f ** 2)); h = lambda f: np.sqrt((f * f + FLOOR * rms * rms) / (1 + FLOOR)) / rms
    return X, f + sd * r.standard_normal(N) * h(f), Xt, ft + sd * r.standard_normal(Nt) * h(ft), b

lsd = lambda t, mu: t[-2] + .5 * np.log(mu ** 2 + np.exp(t[-1]))  # log sd = a + ln(c + mu^2) / 2, c = e^kappa
def nll(t, X, y):
    mu = X @ t[:-2]; ls = lsd(t, mu); return np.sum(ls + .5 * ((y - mu) / np.exp(ls)) ** 2) + len(y) / 2 * np.log(2 * np.pi)

def hess(f, t, h=1e-4):
    E = np.eye(len(t)) * h; return np.array([[(f(t + E[i] + E[j]) - f(t + E[i] - E[j]) - f(t - E[i] + E[j]) + f(t - E[i] - E[j])) / (4 * h * h) for j in range(len(t))] for i in range(len(t))])

def one(N, seed):
    X, y, Xt, yt, b = data(N, seed); n, d = X.shape; XtXi = np.linalg.inv(X.T @ X); bh = XtXi @ X.T @ y; r = y - X @ bh; s2 = r @ r / (n - d)
    g = n; zz = np.sum((y - y.mean()) ** 2); sg = np.sqrt(g / (1 + g) * (r @ r + zz / (1 + g)) / (n - 1) * np.diag(XtXi))  # g-prior: b | y ~ t_{n-1}(g/(1+g) bh, ...)
    hc = np.sqrt(np.diag(XtXi @ (X.T * (r / (1 - np.sum(X @ XtXi * X, 1))) ** 2) @ X @ XtXi))
    T = [minimize(nll, np.r_[bh, .5 * np.log(np.mean(r * r / ((X @ bh) ** 2 + np.exp(k)))), k], (X, y), method="BFGS").x for k in np.log(np.var(y)) + np.r_[-6:7:3]]
    t = min(T, key=lambda u: nll(u, X, y)); C = np.linalg.pinv(hess(lambda u: nll(u, X, y), t)); sv = np.sqrt(np.diag(C))[:d]  # a few starts in kappa; pinv: kappa can be flat (c -> 0)
    l0 = np.sum(stats.norm.logpdf(r, 0, np.sqrt(r @ r / n))); dlz = -nll(t, X, y) - l0 - .5 * np.log(n) - VBITS * np.log(2)  # unit-information charge for c + the root's bits
    cov = lambda e, se, q=Z: np.abs(e - b)[1:] <= q * se[1:]; mt = Xt @ bh; mv = Xt @ t[:d]
    sdv = np.sqrt(np.exp(2 * lsd(t, mv)) + np.einsum("ij,jk,ik->i", Xt, C[:d, :d], Xt)); sdc = np.sqrt(s2 + np.einsum("ij,jk,ik->i", Xt, XtXi * s2, Xt))
    top = np.abs(mt) > np.quantile(np.abs(mt), 2 / 3)
    return dict(ols=cov(bh, np.sqrt(s2 * np.diag(XtXi))), gprior=cov(g / (1 + g) * bh, sg, stats.t.ppf(.95, n - 1)), hc3=cov(bh, hc), var=cov(t[:d], sv),
                p_ols=np.abs(yt - mt) <= Z * sdc, p_var=np.abs(yt - mv) <= Z * sdv, top=top, kappa=t[-1] - np.log(np.var(y)), dlz=dlz)

def hetero():
    for N in (50, 2000):
        R = [one(N, s) for s in range(400)]; m = lambda k: np.mean(np.concatenate([r[k] for r in R]))
        print(f"N={N}: coefficient 90% coverage ols {m('ols'):.3f} gprior {m('gprior'):.3f} hc3 {m('hc3'):.3f} var {m('var'):.3f} | prediction ols {m('p_ols'):.3f} var {m('p_var'):.3f}",
              f"| top |mu| third: ols {np.mean(np.concatenate([r['p_ols'][r['top']] for r in R])):.3f} var {np.mean(np.concatenate([r['p_var'][r['top']] for r in R])):.3f}",
              f"| c / var(y) median {np.exp(np.median([r['kappa'] for r in R])):.1e} | var model preferred (log BF > 0) {np.mean([r['dlz'] > 0 for r in R]):.2f}, median log BF {np.median([r['dlz'] for r in R]):.1f}")

def rule(p=500, N=50, k=5, seed=3, Nt=2000):  # stress.py outliers+pos, p500_n50 (bench_linreg.sim on branch stress, then make())
    import bench_unified as U
    r = np.random.default_rng(seed); beta = np.zeros(p); S = r.choice(p, k, replace=False); beta[S] = r.uniform(.5, 2, k) * r.choice([-1, 1], k)
    X, Xt = r.standard_normal((N, p)), r.standard_normal((Nt, p)); f = 1 + X @ beta; r2 = np.random.default_rng(1000 + seed)
    y = f + f.std() / 10 * r2.standard_normal(N); r2.standard_normal(Nt); o = r2.random(N) < .05; y = y + o * r2.choice([-1, 1], N) * 5 * f.std(); y = y + 1 - y.min()
    R = {n: U.fit1(X, y, n, chains=2, seed=seed) for n in ("normal", "lognormal")}
    for n, q in R.items():
        st, m = q["st"], q["m"]; K = len(st.trees); eta = m.design(st.trees, st.v[1 + K:]) @ st.v[:1 + K]; mu = np.exp(eta) if st.top else eta
        ll = np.sum(stats.norm.logpdf(y, mu, np.sqrt(np.mean((y - mu) ** 2)))) if n == "normal" else np.sum(stats.lognorm.logpdf(y, np.sqrt(np.mean((np.log(y) - np.log(mu)) ** 2)), scale=mu))
        print(n, "MAP", U.key(st), "| logZ %.2f  lev %.2f  max log-lik (scipy density, y scale) %.2f" % (q["logZ"], st.lev, ll))
        if n == "lognormal":  # Jacobian: LogNormal evidence of exp(a + b roots) = Normal evidence of ln y with the same roots - sum ln y
            a, c = G.Model(X, np.log(y), "normal").state(0, st.items()).lev, m.state(1, st.items()).lev; print("  Jacobian check: lev_LN(top 1) - (lev_N(ln y) - sum ln y) = %.2e" % (c - (a - np.log(y).sum())))
    print("true support", sorted(S), "outliers", int(o.sum()), "| y min %.2f max %.2f" % (y.min(), y.max()))

if __name__ == "__main__": FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.; globals()[sys.argv[1]]()
