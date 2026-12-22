"""Why a finished well-specified draw was missed. usage: SHARD=k/n python rand_diag.py ROWS.jsonl OUT.jsonl   (rows of bench_rand.py or rand_like.py)
The MAP is rebuilt from its key and must reproduce the stored lp; the truth is scored under the same Model (rule noise) in every encoding below, best lp kept: v2's own fixed starts, and LM from the true constants.
class: criterion (MAP with its rationals freed refits the noiseless f to 1e-6) | search (truth lp > MAP lp) | prior (truth lev > MAP lev, bits decide) | likelihood (MAP lev >= truth lev).
fit = lev + d/2 log(1 + N) (goodness of fit), d = collapsed reals: lev = fit - parameter cost, so a likelihood miss with d_fit > 0 is decided by the parameter cost, not by the fit."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, json, itertools, numpy as np
from fractions import Fraction
import graph_eml as G, bench_rand as BR, rand_like as L
from bench_unified import shard, key
x = [("x", j) for j in range(12)]; op = lambda o: lambda *a: (o, *a)
sq, cu, inv, sr, ex, ln, sn, cs, sc, sh, mul, div, add, sub = map(op, ("sq", "cube", "inv", "sqrt", "exp", "ln", "sin", "cos", "sc", "sh", "mul", "div", "add", "sub")); one = ("1",); F = Fraction
a, b, c, d = x[:4]; q = div(b, c)
LAW = {  # classic law -> encodings [(top, roots)] of its form with every constant free
 "gravity": [(0, [div(mul(a, b), sq(c))]), (0, [mul(div(b, sq(c)), a)])], "Coulomb": [(0, [mul(div(q, sq(d)), a)]), (0, [div(mul(a, b), mul(c, sq(d)))]), (1, [ln(mul(q, a)), ln(d)])], "kinetic": [(0, [mul(sq(b), a)])], "potential m": [(0, [mul(a, b)])],
 "grav. pot": [(0, [mul(q, a)])], "Kepler": [(1, [ln(a), ln(b)]), (0, [sr(div(cu(a), b))])], "pendulum": [(0, [sr(div(a, b))])], "ideal": [(0, [mul(q, a)])], "Snell": [(0, [mul(div(sn(b), sn(c)), a)]), (1, [ln(mul(sn(b), a)), ln(sn(c))])],
 "relativistic": [(1, [ln(sub(one, sq(q))), ln(a)]), (0, [div(a, sr(sub(one, sq(q))))])], "Gaussian": [(1, [sq(a)]), (0, [ex(sc(sq(a)))])], "I.6.2": [(1, [ln(b), sq(div(a, b))]), (0, [div(ex(sc(sq(div(a, b)))), b)])],
 "Doppler": [(0, [div(mul(a, c), sub(b, c))]), (0, [div(a, sub(one, div(b, c)))]), (1, [ln(div(c, sub(c, b))), ln(a)])], "centripetal": [(0, [mul(div(sq(b), c), a)])], "spring": [(0, [mul(sq(b), a)])],
 "projectile": [(0, [mul(div(sn(sc(b)), c), sq(a))])], "Stefan": [(0, [mul(sq(sq(b)), a)]), (1, [ln(a), ln(b)])], "Lorentz": [(0, [mul(mul(c, d), a), mul(a, b)]), (0, [mul(add(mul(c, d), b), a)])], "sin x": [(0, [sn(a)])], "oscillator": [(0, [mul(cs(sc(b)), a)])],
 "damped": [(0, [mul(cs(sc(a)), ex(sc(a)))])], "x^2": [(0, [add(sq(a), sq(b))]), (0, [sq(a), sq(b)])], "distance": [(0, [sr(add(sq(a), sq(b)))]), (1, [ln(add(sq(a), sq(b)))])], "Planck": [(0, [div(cu(a), sh(ex(div(a, b)), F(-1)))]), (1, [ln(sh(ex(div(a, b)), F(-1))), ln(a)])],
 "Michaelis": [(0, [inv(sh(a))]), (0, [div(a, sh(a))])], "Monod": [(0, [inv(sh(a))]), (0, [div(a, sh(a))])], "Hill n=2": [(0, [inv(sh(sq(a)))])], "Hill n=3": [(0, [inv(sh(cu(a)))])], "logistic": [(0, [inv(sh(ex(sc(a))))])], "Gompertz": [(1, [ex(sc(a))]), (0, [ex(sc(ex(sc(a))))])],
 "allometric": [(1, [ln(a)]), (0, [ex(sc(ln(a)))])], "Arrhenius": [(1, [inv(a)]), (0, [ex(sc(inv(a)))])], "Q10": [(1, [a]), (0, [ex(sc(a))])], "half-life": [(1, [q, ln(a)]), (0, [mul(ex(sc(q)), a)])], "competitive": [(0, [inv(sh(div(sh(b), a)))]), (0, [inv(sh(div(a, sh(b))))])],
 "Lineweaver": [(0, [inv(a)])], "Haldane": [(0, [inv(sh(add(inv(a), sc(a))))]), (1, [ln(sh(add(inv(a), sc(a))))])], "Henderson": [(0, [ln(div(a, b))])], "Nernst": [(0, [mul(ln(q), a)]), (1, [ln(ln(q)), ln(a)])], "Bateman": [(0, [ex(sc(a)), ex(sc(a))]), (0, [sub(ex(sc(a)), ex(sc(a)))])]}
import new_forms; LAW |= {n: v[2] for n, v in new_forms.NEW.items()}
assert all(sum(n.startswith(k) for k in LAW) == 1 for n in L.BC.T)
PW = {1: lambda t: t, 2: sq, 3: cu, .5: sr, -1: inv, -2: lambda t: inv(sq(t)), -.5: lambda t: inv(sr(t))}
def term(s):  # one term string of bench_rand -> [(top, roots)] (coefficient dropped, constants free)
    J = [("x", int(j) - 1) for j in re.findall(r"x(\d+)", s)]; X = J[0]
    if "exp" in s: return [ex(sc(X))]
    if "ln" in s: return [ln(X)]
    if "sin" in s: return [sn(sc(X))]
    if ")" in s: return [inv(sh(PW[int(re.search(r"\^(\d)/", s)[1])](X)))]  # hill: 1 - K^n / (K^n + x^n)
    if "/" in s: return [div(mul(J[0], J[1]), sq(J[2]))] if len(J) == 3 else [div(J[0], J[1])]
    P = [(v, float(e[1:]) if e else 1.) for v, e in zip(J, re.findall(r"x\d+(\^[-\d.]+)?", s))]; pr = lambda T: T[0] if len(T) == 1 else mul(pr(T[:-1]), T[-1])
    n, m = [PW[e](v) for v, e in P if e > 0], [PW[-e](v) for v, e in P if e < 0]
    return [div(pr(n), pr(m)) if n and m else pr(n) if n else inv(pr(m))]
def truths(D_terms, fam):  # encodings of the whole truth
    if fam != "law":
        T = [(0, [r for t in D_terms for r in term(t)])]
        return T + ([(1, [ln(("x", int(j) - 1)) for j in re.findall(r"x(\d+)", D_terms[0])])] if fam == "mult_log" else [])
    E = next(v for k, v in LAW.items() if D_terms[0].startswith(k)); lin = [("x", int(t.split("x")[-1]) - 1) for t in D_terms[1:]]; s = lambda R: sc(R[0]) if len(R) == 1 else add(s(R[:-1]), sc(R[-1]))
    return ([] if lin else E) + [(0, (R if t == 0 else [ex(s(R))]) + lin) for t, R in E]
def parse(k):  # inverse of bench_unified.key
    top = k.startswith("exp: "); s = k[5 * top:]; i = 0
    def num():
        nonlocal i; m = re.match(r"c|-?\d+(/\d+)?", s[i:]); i += m.end(); return () if m[0] == "c" else (F(m[0]),)
    def tree():
        nonlocal i
        if s[i] == "(": i += 1; n = num(); assert s[i:i + 3] == " + "; i += 3; t = tree(); assert s[i] == ")"; i += 1; return ("sh", t, *n)
        if re.match(r"(c|-?\d+(/\d+)?)\*", s[i:]): n = num(); i += 1; return ("sc", tree(), *n)
        m = re.match(r"x\d+|1|[a-z]+", s[i:]); i += m.end()
        if m[0] == "1" or re.fullmatch(r"x\d+", m[0]): return one if m[0] == "1" else ("x", int(m[0][1:]) - 1)
        A = []
        while s[i] != ")": i += 1 + (s[i] == ","); A.append(tree())
        i += 1; return (m[0], *A)
    T = []
    while i < len(s): i += 3 * bool(T); T.append(tree())
    return int(top), T
def exact(M2, top, trees, th=None):  # refit to the noiseless f from several starts -> (max rel error, v)
    best = (np.inf, None, False)
    S = [(k,) * len(trees) for k in range(12)] + (list(itertools.product(range(16), repeat=2)) if len(trees) == 2 else [(k,) * len(trees) for k in range(12, 48)]); S = S if th is None and any(map(G.nth, trees)) else [(0,) * len(trees)]
    for ks in S:
        t0 = th if th is not None else [c for i, e in enumerate(trees) for c in M2.init(e, ks[i] + 4 * trees[:i].count(e))]; v = M2.fit(top, trees, np.array(t0, float), tol=1e-15)[1]
        if v is None: continue
        K = len(trees); sc = np.abs(v[1:1 + K]) * M2.design(trees, v[1 + K:])[:, 1:].std(0) / np.std(np.log(M2.y) if top else M2.y)
        mu = M2.design(trees, v[1 + len(trees):]) @ v[:1 + len(trees)]; mu = np.exp(mu) if top else mu; er = np.abs(mu - M2.y).max() / np.abs(M2.y).max(); best = min(best, (er, v, K > 0 and sc.min() < 1e-6), key=lambda r: r[0])
        if best[0] < 1e-6: break
    return best
def parts(m, top, trees, lev): dd = len(trees) + sum(map(G.nth, trees)); c = dd / 2 * (np.log(m.N) if m.noise == "poisson" else np.log1p(m.N)); return dict(lev=round(lev, 2), bits=round(-m.lprior(top, trees) / G.LN2, 1), d=dd, fit=round(lev + c, 2))
def load(r):
    if "cell" in r: X, y, Xt, ft, _, me, _ = L.cell(r["cell"], r["index"]); return X, y, Xt, ft, "law", me["terms"]
    D = (BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"]); assert D["truth"] == r["truth"]; return D["X"], D["y"], D["Xt"], D["ft"], r["fam"], D["terms"]
def diag(r):
    X, y, Xt, ft, fam, terms = load(r); m, M2 = G.Model(X, y, r["rule_noise"]), G.Model(Xt, ft); m.Pf = X[:48]; top, T = parse(r["rule_key"]); mp = m.state(top, [(t, None) for t in T])
    assert key(mp) == r["rule_key"] and abs(mp.lp - r["rule_lp"]) < .02, (r["rule_key"], key(mp), mp.lp, r["rule_lp"])
    fr = tuple(sorted(map(G.skel, mp.trees), key=repr)); ex_ = [exact(M2, top, fr), exact(M2, top, mp.trees, mp.v[1 + len(T):])]; free_ok = any(e < 1e-6 and not z for e, _, z in ex_); extra = any(e < 1e-6 and z for e, _, z in ex_); best = None; enc = 0
    for t, R in truths(terms, fam):
        R = tuple(sorted(map(G.canon, R), key=repr)); er, v, _ = exact(M2, t, R)
        if er > 1e-6: continue
        enc += 1; s = m.polish(m.state(t, [(e, None) for e in R])); lv = m.fit(t, R, v[1 + len(R):])[0]; cand = [(s.lp, False, parts(m, t, s.trees, s.lev), key(s)), (lv + m.lprior(t, R), True, parts(m, t, R, lv), key(G.State(t, R, 0, 0, None)))]
        best = max([best, *cand] if best else cand, key=lambda c: c[0])
    out = {k: r.get(k) for k in ("cell", "index", "suite", "seed", "fam", "law", "noise_family", "snr", "N", "p", "lvl", "odd", "terms", "rule_noise", "rule_strict", "rule_numeric", "rule_key")}
    if not enc: return out | dict(cls="unencoded")
    lp, warm, tp, tk = best; mq = parts(m, top, mp.trees, mp.lev); D = {k: round(tp[k] - mq[k], 2) for k in tp}
    cls = "ok" if r["rule_strict"] else "criterion" if free_ok else "search" if lp > mp.lp + .01 else "prior" if D["lev"] > 0 else "likelihood"
    return out | dict(cls=cls, extra_root=extra, d_lp=round(lp - mp.lp, 2), truth_key=tk, warm=warm, map=mq, truth_parts=tp, D=D)
WELL = ("normal", "hetero1", "hetero|f|", "lognormal", "poisson")
if __name__ == "__main__":
    R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if not r.get("status") and r.get("noise_family", "normal") in WELL]
    with open(sys.argv[2], "w") as f:
        for r in shard(R): f.write(json.dumps(diag(r), default=lambda o: o.item()) + "\n"); f.flush()
