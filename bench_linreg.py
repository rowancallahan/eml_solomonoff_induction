"""Shared simulator for the sparse linear regression benchmark (5% of inputs active).
sim(p, seed) -> X, y, Xt, yt, beta. p in (100, 500, 1000) -> 5 / 25 / 50 true inputs. N = 2000, test N = 2000.
x ~ N(0, 1) (negative values included), |beta_j| ~ U(0.5, 2) with random sign, intercept 1, noise sd chosen for SNR = 10 (sd(f)/sd(eps)).
score(beta, beta_hat) -> true positives, false positives, missed, max abs coef error on the true support."""
import numpy as np
P, N, SNR = (100, 500, 1000), 2000, 10.
def sim(p, seed, N=N):
    rng = np.random.default_rng(seed); k = max(1, round(.05 * p)); beta = np.zeros(p)
    S = rng.choice(p, k, replace=False); beta[S] = rng.uniform(.5, 2, k) * rng.choice([-1, 1], k)
    X, Xt = rng.standard_normal((N, p)), rng.standard_normal((N, p)); f, ft = 1 + X @ beta, 1 + Xt @ beta
    sd = f.std() / SNR; y, yt = f + sd * rng.standard_normal(N), ft + sd * rng.standard_normal(N)
    assert (beta != 0).sum() == k; return X, y, Xt, yt, beta
def score(beta, bh):
    T, H = set(np.flatnonzero(beta)), set(np.flatnonzero(bh)); tp = sorted(T & H)
    return dict(k=len(T), tp=len(tp), fp=len(H - T), missed=len(T - H), max_err=float(np.max(np.abs(beta[tp] - bh[tp]))) if tp else None)
