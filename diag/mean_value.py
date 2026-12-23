"""Prototype (NOT in the candidate): the finiteness proof with the mean-value form. In every cell each node gets, besides the interval rules, the bound value at the middle +- sum_j max |derivative_j| * half width_j; terms that cancel then cancel here too.
usage: python diag/mean_value.py CODEDIR check | DUMP.pkl [cap]"""
import sys, time, pickle, numpy as np; sys.path[0] = sys.argv[1]; import model as M, infer as I, bench_unified as U; np.seterr(all="ignore"); hp = np.pi / 2
def mul(a, b, c, d): P = np.nan_to_num(np.array([a * c, a * d, b * c, b * d]), nan=0., posinf=np.inf, neginf=-np.inf); return P.min(0), P.max(0)  # (0 * inf: 0, a constant times an unbounded slope)
def mv(e, L, H, ix):  # e frozen -> lower, upper, finite so far, bounds of the derivatives (cells, inputs), value at the middle
    n, u = L.shape; o = e[0]; z = np.zeros((n, u))
    if o == "1": v = np.ones(n); return v, v, np.ones(n, bool), z, z, v
    if o == "x": d = z.copy(); d[:, ix[e[1]]] = 1; j = ix[e[1]]; return L[:, j], H[:, j], np.ones(n, bool), d, d, (L[:, j] + H[:, j]) / 2
    A = [mv(c, L, H, ix) for c in M.kids(e)]; (a, b, g, p, q, s), (c, d, g2, r, t, w) = A[0], A[-1]; k = float(e[2]) if o in ("sc", "sh") else 0; N = lambda v: v[:, None]
    sn = lambda a, b: (np.where(np.ceil((a + hp) / (2 * np.pi)) <= np.floor((b + hp) / (2 * np.pi)), -1., np.minimum(np.sin(a), np.sin(b))), np.where(np.ceil((a - hp) / (2 * np.pi)) <= np.floor((b - hp) / (2 * np.pi)), 1., np.maximum(np.sin(a), np.sin(b))))
    bad = dict(ln=lambda: a <= 0, sqrt=lambda: a < 0, inv=lambda: (a <= 0) & (0 <= b), div=lambda: (c <= 0) & (0 <= d), eml=lambda: (c <= 0) | (b > 700), exp=lambda: b > 700).get(o, lambda: np.zeros(n, bool))(); ok = g & g2 & ~bad
    one = lambda f, lo, hi: (*f, *mul(N(lo), N(hi), p, q)); v = None  # interval of the node, and the chain rule
    if o == "sq": R = one((np.where((a <= 0) & (0 <= b), 0., np.minimum(a * a, b * b)), np.maximum(a * a, b * b)), 2 * a, 2 * b); v = s * s
    elif o == "cube": m = np.where((a <= 0) & (0 <= b), 0., np.minimum(a * a, b * b)); R = one((a ** 3, b ** 3), 3 * m, 3 * np.maximum(a * a, b * b)); v = s ** 3
    elif o == "sqrt": R = one((a ** .5, b ** .5), .5 / b ** .5, .5 / a ** .5); v = s ** .5
    elif o == "inv": R = one((1 / b, 1 / a), -np.maximum(1 / a ** 2, 1 / b ** 2), -np.minimum(1 / a ** 2, 1 / b ** 2)); v = 1 / s
    elif o == "neg": R = -b, -a, -q, -p; v = -s
    elif o == "exp": R = one((np.exp(a), np.exp(b)), np.exp(a), np.exp(b)); v = np.exp(s)
    elif o == "ln": R = one((np.log(a), np.log(b)), 1 / b, 1 / a); v = np.log(s)
    elif o == "sin": R = one(sn(a, b), *sn(a + hp, b + hp)); v = np.sin(s)
    elif o == "cos": x = sn(a, b); R = one(sn(a + hp, b + hp), -x[1], -x[0]); v = np.cos(s)
    elif o == "sc": R = np.minimum(k * a, k * b), np.maximum(k * a, k * b), np.minimum(k * p, k * q), np.maximum(k * p, k * q); v = k * s
    elif o == "sh": R = k + a, k + b, p, q; v = k + s
    elif o == "add": R = a + c, b + d, p + r, q + t; v = s + w
    elif o == "sub": R = a - d, b - c, p - t, q - r; v = s - w
    elif o == "mul": x, y = mul(p, q, N(c), N(d)), mul(r, t, N(a), N(b)); R = *mul(a, b, c, d), x[0] + y[0], x[1] + y[1]; v = s * w
    elif o == "div": Q = mul(a, b, 1 / d, 1 / c); y = mul(r, t, N(Q[0]), N(Q[1])); R = *Q, *mul(p - y[1], q - y[0], N(1 / d), N(1 / c)); v = s / w
    elif o == "eml": x, y = mul(p, q, N(np.exp(a)), N(np.exp(b))), mul(r, t, N(1 / d), N(1 / c)); R = np.exp(a) - np.log(d), np.exp(b) - np.log(c), x[0] - y[1], x[1] - y[0]; v = np.exp(s) - np.log(w)
    rad = (np.maximum(np.abs(R[2]), np.abs(R[3])) * (H - L) / 2).sum(1); rad = np.where(np.isfinite(rad), rad, np.inf); lo, hi = np.maximum(R[0], v - rad), np.minimum(R[1], v + rad)
    return lo, hi, ok & np.isfinite(lo) & np.isfinite(hi), R[2], R[3], v
def finite(e, lo, hi, th, cap=2000):
    e = I.frz(e, iter(th)); u = sorted({M.sub(e, q)[1] for q in M.nodes(e) if M.sub(e, q)[0] == "x"}); ix = {j: i for i, j in enumerate(u)}; L, H = (np.array(v, float)[u][None] for v in (lo, hi)); w = H[0] - L[0] + 1e-300; f = 0
    for d in range(12 * len(u) + 1):
        bad = ~mv(e, L, H, ix)[2]; n = int(bad.sum())
        if not n: return True
        if not u or 2 * (f + n - 1) + 3 > cap: return False
        f += n; l, h = L[bad], H[bad]; j = np.argmax((h - l) / w, 1); r = np.arange(n); a, b = h.copy(), l.copy(); a[r, j] = b[r, j] = (l[r, j] + h[r, j]) / 2; L, H = np.r_[l, b], np.r_[a, h]
    return False
if sys.argv[2] == "check":  # bounds and slopes hold on random points of random cells, for all trees of the level 2 grammar in two inputs
    rng = np.random.default_rng(0); T = I.grammar([0, 1], 2); bad = seen = 0
    for e in T:
        z = I.frz(e, iter(rng.uniform(.3, 2, M.nth(e)))); L = rng.uniform(-2, 3, (20, 2)); H = L + rng.uniform(0, 1.5, (20, 2)); lo, hi, ok, p, q, _ = mv(z, L, H, {0: 0, 1: 1}); X = L[:, None] + (H - L)[:, None] * rng.random((20, 50, 2)); v = M.ev(z, X.reshape(-1, 2), None).reshape(20, 50); tol = 1e-7 * (1 + np.abs(v)); K = np.where(ok)[0]; seen += len(K)
        D = np.stack([(M.ev(z, (X + 1e-6 * np.eye(2)[j]).reshape(-1, 2), None).reshape(20, 50) - v) / 1e-6 for j in (0, 1)], 2); td = 1e-3 * (1 + np.abs(D) + np.abs(v)[..., None]); bad += ((v < lo[:, None] - tol) | (v > hi[:, None] + tol) | ~np.isfinite(v))[K].sum() + ((D < p[:, None] - td) | (D > q[:, None] + td))[K].any(2).sum()
    print(len(T), "trees,", seen, "cells bounded,", bad, "points outside their bounds"); assert not bad
else:
    D = pickle.load(open(sys.argv[2], "rb")); lo, hi = D["lo"], D["hi"]; S = D["states"][:60]; print(sys.argv[2].split("/")[-1], "reported %.1f (error %.4f)" % (D["reported"], next(z[4] for z in D["states"] if abs(z[3] - D["reported"]) < 1e-6)))
    for cap in map(int, sys.argv[3:] or (2000, 20000)):
        t = time.time(); ok = [all(finite(e, lo, hi, th, cap) for e, th in M.State(tp, tr, l, 0., v).items()) for tp, tr, v, l, _ in S]; k = next((i for i, o in enumerate(ok) if o), None); print(f"  cap {cap:7,d}: proven {sum(ok)} of 60, first {k is not None and (k + 1, round(S[k][3], 1), 'error', round(S[k][4], 4))}, {(time.time() - t) / 60:.3f} s per state", flush=True)
