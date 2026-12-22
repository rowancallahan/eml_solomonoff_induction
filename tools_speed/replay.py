# replay recorded fits with a fit variant: python replay.py rec.pkl nsample own vp chunk mult tol
import sys, os, time, pickle, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd()); import srbench as S
sys.path.insert(0, "/home/user/eml_solomonoff_induction"); import graph_eml as G
from graph_eml import ev, nth, INF, RANK, least_squares
def fit(s, top, trees, th0, tol=1e-9, own=1, vp=0, chunk=0, mult=40, stall=0, ftol=None):
    K, n = len(trees), len(th0); nt = [nth(e) for e in trees]; cut = np.cumsum([0] + nt); D = s.design(trees, th0); var = [k for k in range(K) if nt[k]]; own_ = np.repeat(range(K), nt)
    if not (np.isfinite(D).all() and np.abs(D).max() < 1e12): return -INF, None, None
    cur = [np.array(th0, float)]
    def des(th):
        if not own or not np.array_equal(th, cur[0]):
            for k in var: D[:, 1 + k] = ev(trees[k], s.X, iter(th[cut[k]:cut[k + 1]]))
            cur[0] = th.copy()
        return D
    def dcol(th, i):  # d column / d constant i (own tree only)
        k = own_[i]; t2 = th[cut[k]:cut[k + 1]].copy(); hi = 1e-7 * (1 + abs(th[i])); t2[i - cut[k]] += hi; return k, (ev(trees[k], s.X, iter(t2)) - D[:, 1 + k]) / hi
    f = lambda v: s.res(top, des(v[1 + K:]) @ v[:1 + K])
    def jac(v):
        c, th = v[:1 + K], v[1 + K:]; eta = des(th) @ c; h = 1e-7 * (1 + np.abs(eta)); g = (s.res(top, eta + h) - s.res(top, eta)) / h; J = np.empty((s.N, len(v))); J[:, :1 + K] = g[:, None] * D
        if own:
            for i in range(n): k, d = dcol(th, i); J[:, 1 + K + i] = g * c[1 + k] * d
        else:
            for i in range(n): t2 = th.copy(); hi = 1e-7 * (1 + abs(th[i])); t2[i] += hi; J[:, 1 + K + i] = g * (des(t2) @ c - eta) / hi
            des(th)
        return J
    w, t = s.work(top); sw = np.sqrt(w); v = np.r_[np.linalg.lstsq(D * sw[:, None], t * sw, rcond=None)[0], th0]; lin = (s.noise, top) in (("normal", 0), ("lognormal", 1))
    rank = lambda J: (nJ := np.linalg.norm(J, axis=0), np.isfinite(J).all() and (nJ > 0).all() and (sv := np.linalg.svd(J / nJ, compute_uv=False))[-1] > RANK * sv[0])[1]
    if n and vp and lin:  # variable projection: LM over the constants, a and b profiled out (Kaufman Jacobian)
        def pro(th):
            A = des(th)
            if not (np.isfinite(A).all() and np.abs(A).max() < 1e12): return None, None
            sc = np.linalg.norm(A, axis=0); Q, R = np.linalg.qr(A / sc); return Q, np.linalg.lstsq(R, Q.T @ s.z, rcond=None)[0] / sc
        def fv(th): Q, c = pro(th); return np.full(s.N, s.big) if Q is None else s.z - D @ c
        def jv(th):
            Q, c = pro(th); J = np.zeros((s.N, n))
            if Q is None: return J
            for i in range(n): k, d = dcol(th, i); d = c[1 + k] * d; J[:, i] = Q @ (Q.T @ d) - d
            return np.nan_to_num(J, nan=0, posinf=0, neginf=0)
        th = least_squares(fv, v[1 + K:], jv, method="lm", xtol=tol, ftol=tol, gtol=tol, max_nfev=mult * (n + 1)).x; c = pro(th)[1]
        if c is None: return -INF, None, None
        v = np.r_[c, th]
    elif n or not lin:
        bad = 0
        for it in range(mult // abs(chunk) if chunk else 1):
            r = least_squares(f, v, jac, method="lm", xtol=tol, ftol=ftol or tol, gtol=tol, max_nfev=(abs(chunk) or mult) * (len(v) + 1)); v = r.x
            l1 = s.lev(2 * r.cost, K + n)
            if r.status != 0 or stall and it and l1 - l0 < stall: break
            l0 = l1
            if chunk: bad = bad + 1 if not rank(jac(v)) else 0
            if bad > (chunk < 0): return -INF, v, None
    rr, J = f(v), jac(v); nJ = np.linalg.norm(J, axis=0)
    if not (np.isfinite(J).all() and (nJ > 0).all() and (np.abs(rr) < s.big).all()): return -INF, v, J
    sv = np.linalg.svd(J / nJ, compute_uv=False); return (s.lev(rr @ rr, K + n) if sv[-1] > RANK * sv[0] else -INF), v, J
if __name__ == "__main__":
    rec = pickle.load(open(sys.argv[1], "rb")); ns = int(sys.argv[2]); kw = dict(own=int(sys.argv[3]), vp=int(sys.argv[4]), chunk=int(sys.argv[5]), mult=int(sys.argv[6]), tol=float(sys.argv[7]), stall=float(sys.argv[8]), ftol=float(sys.argv[9]) if len(sys.argv) > 9 else None)
    if rec.get("rand"):
        sys.path.insert(0, "/tmp/claude-0/s/497454863627/scratchpad/w_base"); import bench_rand as BR; D = BR.sim_rand(int(rec["name"])); X, y = D["X"], D["y"]
    else: X, y, *_ = S.load(rec["name"], 0.0, 0)
    F = [f for f in rec["F"] if len(f[3])]; F = F[::max(1, len(F) // ns)]; M = {}
    for nz in {f[0] for f in F}:
        M[nz] = G.Model(X, y, nz)
    t = time.time(); L = np.array([fit(M[f[0]], f[1], f[2], f[3], **{k: v for k, v in kw.items()})[0] for f in F]); t = time.time() - t; L0 = np.array([f[4] for f in F]); t0 = sum(f[5] for f in F)
    d = L - L0; fin = np.isfinite(L) & np.isfinite(L0); d = d[fin]
    print(f"{rec['name'][:22]:22s} {str(list(kw.values())):24s} n {len(F)} time {t0:5.1f} -> {t:5.1f} | fin->-inf {np.sum(np.isfinite(L0) & ~np.isfinite(L)):3d} -inf->fin {np.sum(~np.isfinite(L0) & np.isfinite(L)):3d} | worse>.01 {np.mean(d < -.01):.3f} >1 {np.mean(d < -1):.3f} | better>.01 {np.mean(d > .01):.3f} >1 {np.mean(d > 1):.3f} | mean d {d.mean():.3f}")
