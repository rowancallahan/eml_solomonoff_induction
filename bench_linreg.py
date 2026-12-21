"""Shared simulator for the sparse linear regression benchmark.
sim(p, seed, N=2000, k=None, inter=False) -> X, y, Xt, yt, beta, gamma.
  k defaults to 5% of p (p = 100 / 250 / 500 / 1000 -> 5 / 12 / 25 / 50 true inputs). inter=True adds one interaction 1.5 * x_a * x_b
  between two true inputs (gamma = (a, b, 1.5), else None). x ~ N(0, 1), |beta_j| ~ U(0.5, 2) random sign, intercept 1, SNR = 10.
REGIMES: the named settings every method runs (5 seeds each). The p > n settings use k = 5: support recovery needs roughly
  n >~ 2 k log(p / k), so 25-50 true inputs from 50 samples is information-theoretically impossible for any method.
score(beta, beta_hat, gamma=None, gamma_hat=None) -> tp, fp, missed, max abs coef error on the true support, interaction found."""
import numpy as np
SNR = 10.
REGIMES = {f"p{p}": dict(p=p) for p in (100, 250, 500, 1000)} | {f"p{p}_int": dict(p=p, inter=True) for p in (100, 250, 500, 1000)} \
    | {f"p{p}_n50": dict(p=p, N=50, k=5) for p in (500, 1000)} | {f"p{p}_n50_int": dict(p=p, N=50, k=5, inter=True) for p in (500, 1000)}
def sim(p, seed, N=2000, k=None, inter=False, Nt=2000):
    rng = np.random.default_rng(seed); k = k or max(1, round(.05 * p)); beta = np.zeros(p)
    S = rng.choice(p, k, replace=False); beta[S] = rng.uniform(.5, 2, k) * rng.choice([-1, 1], k)
    gamma = (int(S[0]), int(S[1]), 1.5) if inter else None
    F = lambda X: 1 + X @ beta + (gamma[2] * X[:, gamma[0]] * X[:, gamma[1]] if inter else 0)
    X, Xt = rng.standard_normal((N, p)), rng.standard_normal((Nt, p)); f, ft = F(X), F(Xt)
    sd = f.std() / SNR; y, yt = f + sd * rng.standard_normal(N), ft + sd * rng.standard_normal(Nt)
    assert (beta != 0).sum() == k and np.isfinite(y).all(); return X, y, Xt, yt, beta, gamma
def score(beta, bh, gamma=None, gh=None):
    T, H = set(np.flatnonzero(beta)), set(np.flatnonzero(bh)); tp = sorted(T & H)
    ok_int = None if gamma is None else gh is not None and {gh[0], gh[1]} == {gamma[0], gamma[1]} and abs(gh[2] - gamma[2]) < .3
    return dict(k=len(T), tp=len(tp), fp=len(H - T), missed=len(T - H), interaction=ok_int,
                max_err=float(np.max(np.abs(beta[tp] - bh[tp]))) if tp else None)
