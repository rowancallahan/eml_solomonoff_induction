"""Numbers behind notes/theory.md; its theorems on the prior, the evidence and the bound are asserted here on examples (the proofs are in the note).   python check_theory.py   (about 10 s)"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import itertools, collections, numpy as np, model as M
from math import log, lgamma, factorial; from scipy.special import logsumexp
Z = 2. ** -M.LZ; un = [o for o in M.BITS if o not in M.B]; u, b = (Z * sum(2. ** -M.BITS[o] for o in S) for S in (un, M.B)); leaf = .75 * Z; near = lambda a, b, e=1e-9: abs(a - b) <= e * max(1, abs(a), abs(b))
# T1 one node: the shares of all symbols sum to 1; constants: free or rational, at most 1; T2 trees: smallest root of m = leaf + u m + b m^2
R = sum(2. ** -M.rat_bits(M.Fraction(s * n, d)) for n in range(1, 400) for d in range(1, 400) if np.gcd(n, d) == 1 for s in (1, -1)); m = lambda l: ((1 - u) - np.sqrt((1 - u) ** 2 - 4 * b * l)) / (2 * b)
assert near(.5 * Z + leaf + u + b, 1) and 2. ** -M.CF + 2. ** -M.CR * R <= 1 and m(leaf) < 1 and m(leaf + .5 * Z) < 1
x = l = leaf
for _ in range(5000): x = l + u * x + b * x * x
assert near(x, m(leaf)); print(f"T1 symbols sum to {.5 * Z + leaf + u + b:.12f}; children per node {u + 2 * b:.4f}\nT2 all trees sum to {m(leaf):.4f} without pointers, at most {m(leaf + .5 * Z):.4f} with them")
for w in (.3, M.SHARE, .7): r = w + (1 - w) / (1 - M.W0) * (m(leaf) - M.W0); print(f"   w = {w}: a root sums to {r:.3f}, so each one pays {-np.log2(r):.2f} hidden bits; normalised: stop {1 - r / 2:.2f}, share of plain inputs {w / r:.2f}")
# T2b the share of symbolic trees by Prior.symbolic, against iterating the depth (constants counted in full); valid and falling for every nest >= 0; and a draw of 200,000 trees
for d in (0., 1., 2., 4., 20.):
    P = M.Prior(nest=d); L = {o: 2. ** -b for o, b in P.bits.items()}; lf, cc, uu, bb = L["x"] + L["1"], L["sc"] + L["sh"], sum(L[o] for o in M.U), sum(L[o] for o in M.B); m1 = m0 = 0.
    for _ in range(20000): m0, m1 = lf + cc * m0 + uu * m1 + bb * m1 * m1, lf + cc * m1 + (uu * m1 + bb * m1 * m1) / 2 ** d
    assert near(P.symbolic(), (m0 - L["x"]) / (1 - L["x"]), 1e-3) and m0 < 1; print(f"   nest = {d:4}: trees sum to {m0:.4f}; default w, stop mean plain {P.plain:.3f}, ends {P.ends:.3f}")
# T3 w: a true mixture v / p + (1 - v) grammar is the package's prior at w = v + (1 - v) W0
for p, v in itertools.product((1, 7, 50), (0, .3, .9)):
    w = v + (1 - v) * M.W0; X, T = ("x", 0), ("sin", ("x", 0)); G = lambda e: 2. ** -M.bits([e], p, M.W0); assert near(2. ** -M.bits([X], p, w), v / p + (1 - v) * G(X)) and near(2. ** -M.bits([T], p, w), (1 - v) * G(T))
print(f"T3 default w = {M.SHARE} is the mixture with share {(M.SHARE - M.W0) / (1 - M.W0):.4f} of plain inputs")
# T4 evidence of a linear graph against the integral over b and sigma done numerically; T5 affine invariance; A1 the same integral for a free constant: the formula is exact for the linearised model only
rng = np.random.default_rng(0); N = 40; X = rng.uniform(.5, 2.5, (N, 2)); g = N; c = lambda v: v - v.mean()
def grid(y, f, J):  # log p(y | G) / p(y | no roots): parameters q = (b, d), prior q ~ N(0, g s2 (J'J)^-1); s2 in closed form, q on a grid of +- 9 posterior sd
    yy, A = c(y) @ c(y), J.T @ J; k = len(A); L = np.linalg.inv(np.linalg.cholesky(A * (1 + 1 / g))).T; q0 = np.linalg.solve(A * (1 + 1 / g), J.T @ c(y)); s = np.sqrt(((c(y) - J @ q0) ** 2).sum() / N + q0 @ A @ q0 / g / N)
    t = np.linspace(-9, 9, 241); E = np.array(np.meshgrid(*[t] * k, indexing="ij")).reshape(k, -1).T; q = q0 + s * E @ L.T; r = np.array([((c(y) - c(f(v))) ** 2).sum() + v @ A @ v / g for v in q])
    return np.linalg.slogdet(A)[1] / 2 - k / 2 * log(np.pi * g) + lgamma((N - 1 + k) / 2) - lgamma((N - 1) / 2) + (N - 1) / 2 * log(yy) + logsumexp(-(N - 1 + k) / 2 * np.log(r)) + k * log((t[1] - t[0]) * s) + np.linalg.slogdet(L)[1]
y = 1 + .5 * X[:, 0] - .3 * X[:, 1] + .4 * rng.standard_normal(N); mod = M.Model(X, y); s0 = mod.score(0, []).lev; J = np.c_[c(X[:, 0]), c(X[:, 1])]; a = mod.score(0, [("x", 0), ("x", 1)]).lev - s0; assert near(a, grid(y, lambda v: X @ v, J), 1e-6)
m2 = M.Model(X * [3., 1.] + [5., 0.], y); assert near(m2.score(0, [("x", 0)]).lev, mod.score(0, [("x", 0)]).lev); print(f"T4 linear evidence {a:.8f} = integral; T5 unchanged under x -> 3 x + 5")
print("A1 a free constant: formula minus integral (nats), unit-information prior centred at the fit"); D = []
for name, tree, f, th in (("exp(c x)", ("exp", ("sc", ("x", 0))), lambda x, c: np.exp(c * x), .7), ("ln(x + c)", ("ln", ("sh", ("x", 0))), lambda x, c: np.log(x + c), .5), ("sin(c x)", ("sin", ("sc", ("x", 0))), lambda x, c: np.sin(c * x), 2.)):
    for snr in (2, 10, 50):
        v = f(X[:, 0], th); y = v + v.std() / snr * rng.standard_normal(N); mod = M.Model(X, y); st = mod.score(0, [tree]); _, bh, t = st.v; h = 1e-5; F = lambda q: np.nan_to_num(q[0] * f(X[:, 0], t + q[1]), nan=1e3); J = np.c_[c(f(X[:, 0], t)), bh * c(f(X[:, 0], t + h) - f(X[:, 0], t - h)) / (2 * h)]
        D.append(st.lev - mod.score(0, []).lev - grid(y, F, J)); print(f"   {name:10} snr {snr:2}: {D[-1]:+.3f}")
# T6 repeated trees: for any prior that treats the copies alike the integral has c! equal modes, one of which is fitted
y = 2 * np.sin(2 * X[:, 0]) + np.sin(5 * X[:, 0]) + .2 * rng.standard_normal(N); t = np.linspace(.2, 7, 120); yy = c(y) @ c(y)
def lr(a, b): V = np.c_[c(np.sin(a * X[:, 0])), c(np.sin(b * X[:, 0]))]; q = np.linalg.lstsq(V, c(y), rcond=None)[0]; return -(N - 1) / 2 * np.log1p(g * ((c(y) - V @ q) ** 2).sum() / yy)
W = np.array([[lr(a, b) if a != b else -np.inf for b in t] for a in t]); lo = logsumexp(W[np.triu_indices(120, 1)]); assert near(logsumexp(W) - lo, log(2)); print("T6 two equal trees: whole integral = 2! x the half with c1 < c2")
# T7 variational identity and T8 bound, on every graph of up to 2 of 40 small trees
T = [t for t in [("x", 0), ("x", 1)] + [(o, ("x", j)) for o in M.U if o != "neg" for j in (0, 1)] + [(o, ("x", 0), ("x", 1)) for o in ("mul", "div", "eml")]]; y = 1 + X[:, 0] * X[:, 1] * .3 + .4 * rng.standard_normal(N); mod = M.Model(X, y); S = np.array([mod.score(0, list(q)).lp for k in range(3) for q in itertools.combinations(T, k)]); S = S[np.isfinite(S)]; Zt = logsumexp(S); p = np.exp(S - Zt); last = -np.inf
for n in (1, 5, 30, len(S)):
    i = rng.permutation(len(S))[:n] if n < 30 else np.arange(n); q = np.exp(S[i] - logsumexp(S[i])); kl = (q * np.log(q / p[i])).sum(); bound = logsumexp(S[i]); assert near(kl, -log(p[i].sum()), 1e-9) and near(bound, Zt + log(p[i].sum())) and all((r * np.log(r / p[i])).sum() >= kl - 1e-12 for r in rng.dirichlet(np.ones(n), 200)); print(f"T7 {n:3} of {len(S)} graphs: KL = -log p(S|y) = {kl:.4f}, bound - log p(y) = {bound - Zt:.4f}")
# T8 the intercept: dropping it gains at most log(1 + N) / 2
print(f"T8 intercept left out of the score: error of a score between {-log(2):.2f} and {.5 * log(1 + N) - log(2):.2f} nats at N = {N}")
# R1 pointer price depends on the order of the roots
A, B_, C_ = ("mul", ("x", 0), ("x", 1)), ("exp", ("mul", ("x", 0), ("x", 1))), ("ln", ("x", 0)); print("R1 bits of one set in its 6 orders:", sorted({round(float(M.bits(list(q), 2, .5)), 3) for q in itertools.permutations((A, B_, C_))}))
# G2 the sampler's bound, on a small space: q = the normalised prior, a share eps of independence proposals from it, the rest a symmetric walk; TV(n) <= (1 - eps Z / M)^n; G1 max evidence
eps = .1; keep = [(q, s) for k in range(3) for q in itertools.combinations(T, k) if np.isfinite((s := mod.score(0, list(q))).lp)]; lev = np.array([s.lev for _, s in keep]) - s0 * 0; null = mod.score(0, []).lev; K = np.array([len(q) for q, _ in keep]); assert (lev - null <= (N - 1 - K) / 2 * log(1 + N) + 1e-9).all()
pr = np.exp([s.lpr for _, s in keep]); pr /= pr.sum(); L = np.exp(lev - lev.max()); pi = pr * L; Zq = pi.sum(); pi /= Zq; n = len(pi); P = np.zeros((n, n))
for share, Q in ((eps, np.tile(pr, (n, 1))), (1 - eps, (np.eye(n, k=1) + np.eye(n, k=-1)) / 2)): A = Q * np.minimum(1, np.where(Q > 0, pi[None] * Q.T / np.where(Q > 0, pi[:, None] * Q, 1), 0)); np.fill_diagonal(A, 0); P += share * (A + np.diag(1 - A.sum(1)))
assert np.allclose(pi @ P, pi) and np.allclose(pi[:, None] * P, (pi[:, None] * P).T) and (P >= eps * Zq * pi[None] - 1e-15).all(); R_ = np.linalg.matrix_power(P, 200); tv = abs(R_ - pi).sum(1).max() / 2; assert tv <= (1 - eps * Zq) ** 200 + 1e-12
print(f"G2 {n} graphs, eps = .1: Z / M = {Zq:.2e} with M the largest evidence here; after 200 steps TV = {tv:.3f} <= bound {(1 - eps * Zq) ** 200:.3f}; with the general bound M = (1 + N)^((N - 1) / 2) the rate is 10^{(log(Zq) + lev.max() - null - (N - 1) / 2 * log(1 + N)) / log(10):.0f}")
# G6 growing N, linear terms: log odds of the true equation {x1} against a smaller, a wrong and a larger one
for N_ in (50, 500, 5000, 50000):
    D_ = []
    for _ in range(40): X_ = rng.uniform(.5, 2.5, (N_, 2)); m_ = M.Model(X_, 1 + .3 * X_[:, 0] + rng.standard_normal(N_)); f = lambda *j: m_.score(0, [("x", i) for i in j]).lev; D_.append((f(0) - f(), f(0) - f(1), f(0) - f(0, 1)))
    a_ = np.median(D_, 0); print(f"G6 N = {N_:5}, median of 40: true minus none {a_[0]:8.1f}, minus wrong input {a_[1]:8.1f}, minus one term too many {a_[2]:5.1f} (log(N) / 2 = {log(N_) / 2:.1f})")
# T9 the eml network behind every macro (E = one node; the templates are those of macro_eml.py, proved in lean/): value, nodes, depth
NEG = "111{a}1EEE1EE11E1EE"; ML = "1111{b}EE1EE{a}E1EE1E"; LN = "11{a}E1EE"; DV = "111{b}EE1EE1{a}E1EE1E"; SB = LN + "{b}1EE"; F = lambda t, a="x", b="y": t.replace("{a}", a).replace("{b}", b); SQ = F(ML, "x", "x"); E_ = dict(eml="{a}{b}E", exp="{a}1E", ln=LN, sub=SB, neg=NEG, inv="111{a}EE1EE11E1EE1E", mul=ML, div=DV, add=LN + F(NEG, "{b}") + "1EE", sq=SQ, cube=F(ML, "x", SQ), sqrt=F("{a}1E", F(DV, LN, F(SB, "1", "11111EEE1EE11E1EE"))))
def net(s, x, y):
    st = []
    for q in s:
        if q == "E": (r, i, j), (l, n, d) = st.pop(), st.pop(); st.append((np.exp(l) - np.log(r), i + n + 1, 1 + max(j, d)))
        else: st.append(({"1": 1., "x": x, "y": y}[q] + 0j, 0, 0))
    assert len(st) == 1; return st[0]
print("T9 macro: eml nodes / depth: ", end="")
for o, s in E_.items():
    for x_, y_ in ((.7, 1.3), (2.2, .4)): v, n_, d_ = net(F(s), x_, y_); w_ = M.U[o](x_) if o in M.U else M.B[o](x_, y_); assert abs(v - w_) < 1e-9, (o, v, w_)
    print(f"{o} {n_}/{d_}", end=", ")
print("sin 183/42, cos 142/48 (sizes from the Lean table, not run here)")
# E fast = exact + two errors: shares on a subset with evidence off by up to e, against the exact posterior; the bound and the certificate of the best equation
for t in range(3000):
    n_ = rng.integers(3, 12); L_ = rng.normal(0, 3, n_); P_ = np.exp(L_ - logsumexp(L_)); k_ = rng.integers(2, n_); e_ = rng.choice([0., .1, 1.]); i_ = rng.permutation(n_)[:k_]; h_ = L_[i_] + rng.uniform(-e_, e_, k_); s_ = np.exp(h_ - logsumexp(h_)); mm = 1 - P_[i_].sum(); lo, hi = (1 - mm) * np.exp(-2 * e_) * s_, (1 - mm) * np.exp(2 * e_) * s_
    assert (lo <= P_[i_] + 1e-12).all() and (P_[i_] <= hi + 1e-12).all(); b_ = int(np.argmax(s_)); g_ = np.sort(h_)[-1] - np.sort(h_)[-2]; assert not (g_ > 2 * e_ and lo[b_] > mm) or i_[b_] == np.argmax(P_)
print("E shares within exp(+-2e) (1 - m), and the best equation when the certificate holds: 3,000 random cases")
