"""Evidence of noise = "bernoulli" (Model.logit: Newton + Laplace) against brute force: the integral over a and b of likelihood x prior on a grid along the principal axes of the posterior, 1 or 2 terms, N = 30 to 200.   usage: python check_bernoulli.py DIR   (DIR: 9db21775 + bernoulli.patch)"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, sys.argv[1]); import numpy as np, model as M; from scipy.special import logsumexp
def brute(F, y, v, half, n):  # flat on a, b ~ N(0, N / w0 (F'F)^-1) with its full constant -> log evidence
    C = F - F.mean(0); d = C.shape[1]; q = y.mean(); w0 = q * (1 - q) / len(y); A = np.c_[np.ones(len(y)), C]; m = np.r_[v[0] + F.mean(0) @ v[1:], v[1:]]; p = 1 / (1 + np.exp(-A @ m)); P = w0 * C.T @ C; H = (A * (p * (1 - p))[:, None]).T @ A; H[1:, 1:] += P
    l, U = np.linalg.eigh(H); S = U / np.sqrt(l); g = np.linspace(-half, half, n); Z = np.stack(np.meshgrid(*[g] * (d + 1), indexing="ij"), -1).reshape(-1, d + 1); L = []
    for z in np.array_split(Z, len(Z) // 4000 + 1): T = m + z @ S.T; e = T @ A.T; L.append(-np.logaddexp(0, -(2 * y - 1) * e).sum(1) - ((T[:, 1:] @ P) * T[:, 1:]).sum(1) / 2)
    return logsumexp(np.concatenate(L)) + (d + 1) * np.log(g[1] - g[0]) - np.log(l).sum() / 2 + np.linalg.slogdet(P)[1] / 2 - d / 2 * np.log(2 * np.pi)
if __name__ == "__main__":
    rng = np.random.default_rng(26122026); R = []
    for k in range(80):
        N, d, sep = int(rng.choice([30, 60, 100, 200])), 1 + k % 2, k % 8 >= 6; X = rng.uniform(-2, 2, (N, 3)); T = [[("x", 0)], [("sq", ("x", 0))], [("x", 0), ("mul", ("x", 1), ("x", 2))], [("x", 0), ("sq", ("x", 1))]][(d - 1) * 2 + (k // 2) % 2]; T = sorted(T, key=repr); F = np.array([M.ev(e, X, None) for e in T]).T; e = (F - F.mean(0)) @ (rng.uniform(.3, 2, d) * rng.choice([-1, 1], d)) + rng.uniform(-1, 1)
        y = (e > np.median(e)) * 1. if sep else (rng.random(N) < 1 / (1 + np.exp(-e))) * 1.; s = M.Model(X, y, "bernoulli").score(0, T); B = [brute(F, y, s.v, h, n) for h, n in (((12, 121), (18, 241)) if d == 1 else ((9, 55), (14, 113)))]; assert abs(B[0] - B[1]) < 2e-3, (k, B); assert np.isfinite(s.lev) and np.abs(s.v).max() < 1e3; R.append((N, d, sep, s.lev - B[1]))
    for sep in (False, True):
        for N in (30, 60, 100, 200): D = [r[3] for r in R if r[0] == N and r[2] == sep]; print("separated" if sep else "ordinary ", f"N = {N}: {len(D)} cases, Laplace - exact: mean {np.mean(D):+.3f}, largest |difference| {np.abs(D).max():.3f} nats") if D else None
    a, b = (max(abs(r[3]) for r in R if r[2] == s) for s in (False, True)); print(f"MARK 1: ordinary {a:.3f} (at most .5), separated {b:.3f} (at most 1): {'met' if a <= .5 and b <= 1 else 'FAILED'}")
