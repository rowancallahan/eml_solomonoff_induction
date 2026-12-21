"""Tests of box_filter.py (notes/box_filter.md).   python box_test.py sound | real NAME | sim rand SEED | sim classic NAME    (rows -> results/box_filter.jsonl)"""
import sys, json, re, time, numpy as np, graph_eml as G, bench_unified as U, bench_classic as BC, bench_rand as BR, box_filter as F
CAPS = {"finite": np.inf, "cap10": 10., "cap1000": 1000.}  # cap1000: added after seeing the cap10 results (post hoc)
CL = list(BC.T)[::2]; a, b, c, d = [("x", j) for j in range(4)]; r2 = lambda y, p: float(1 - np.mean((y - p) ** 2) / np.var(y))
P = {-2: lambda t: ("inv", ("sq", t)), -1: lambda t: ("inv", t), -.5: lambda t: ("inv", ("sqrt", t)), .5: lambda t: ("sqrt", t), 1: lambda t: t, 2: lambda t: ("sq", t), 3: lambda t: ("cube", t)}
LAW = dict(zip(CL, [(0, ("div", ("mul", a, b), P[2](c))), (0, ("mul", a, P[2](b))), (0, ("div", ("mul", a, b), c)), (0, ("sqrt", ("div", a, b))), (0, ("div", ("mul", a, ("sin", b)), ("sin", c))),
    (0, ("exp", ("sc", P[2](a), -.5))), (0, ("div", ("mul", a, c), ("sub", c, b))), (0, ("mul", a, P[2](b))), (0, ("mul", a, P[2](P[2](b)))), (0, ("sin", a)), (0, ("mul", ("cos", ("sc", a, 2.)), ("exp", ("sc", a, -.3)))),
    (0, ("sqrt", ("add", P[2](a), P[2](b)))), (0, ("div", a, ("sh", a, .5))), (0, ("inv", ("sh", P[3](("inv", a)), 1.2 ** -3))), (0, ("inv", ("sh", ("exp", ("sc", a, -.8)), 1 / 9))), (1, ("ln", a)), (0, ("exp", ("sc", a, .0833))),
    (0, ("div", a, ("add", ("sc", b, 5 / 3), ("sh", a, .5)))), (0, ("div", a, ("add", ("sh", a, .5), ("sc", P[2](a), 1 / 3)))), (0, ("mul", a, ("ln", ("div", b, c))))]))
def term(s):  # one term string of bench_rand -> frozen tree
    s = s.split("*", 1)[1]; X = lambda t: ("x", int(t) - 1); m = lambda r: (re.fullmatch(r, s) or [None])
    if (g := re.fullmatch(r"x(\d+)\^(\d)/\(([\d.]+)\^\d\+x\d+\^\d\)", s)): return ("inv", ("sh", P[-1](P[int(g[2])](X(g[1]))), float(g[3]) ** -int(g[2])))
    if (g := re.fullmatch(r"(sin|exp)\((.+)\*x(\d+)\)", s)): return (g[1], ("sc", X(g[3]), float(g[2])))
    if (g := re.fullmatch(r"ln\(x(\d+)\)", s)): return ("ln", X(g[1]))
    f = [P[float(v[2] or 1) * (-1 if v[0] == "/" else 1)](X(v[1])) for v in re.findall(r"([*/]?)x(\d+)(?:\^(-?[\d.]+))?", s)]; t = f[0]
    for q in f[1:]: t = ("mul", t, q)
    return t
def truth(suite, k, D):  # the true structure as a State fitted to the noiseless f (asserted exact)
    if suite == "classic": top, R = LAW[k][0], [LAW[k][1]]
    elif D["meta"]["fam"] == "law": top, r = LAW[D["terms"][0]]; R = [r] + [("x", int(t[1:]) - 1) for t in D["terms"][1:]]
    else: top, R = 0, [term(t) for t in D["terms"]]
    m = G.Model(D["Xt"], D["ft"]); st = m.state(top, [G.split(e) for e in R]); err = np.abs(U.pred(st, D["Xt"]) - D["ft"]).max() / np.abs(D["ft"]).max(); assert err < 1e-6, (suite, k, R, err); return st
def rows(st, m, B, y, Xi, yi, Xe, ye):  # base and filtered report: R2, |error| > 10 sd(y train), time
    out = dict(base=dict(key=U.key(st)[:300], lp=st.lp, r2_in=r2(yi, U.pred(st, Xi)), r2_ex=r2(ye, U.pred(st, Xe)), n_bad=int((~(np.abs(U.pred(st, Xe) - ye) <= 10 * y.std())).sum()), ival=F.mean_ival(st, *B).tolist()))
    for n, cap in CAPS.items(): t = time.time(); s = F.pick(m, st, B, y, cap); t = time.time() - t; out[n] = dict(rejected=s is not st, key=U.key(s)[:300], lp=s.lp, r2_in=r2(yi, U.pred(s, Xi)), r2_ex=r2(ye, U.pred(s, Xe)), n_bad=int((~(np.abs(U.pred(s, Xe) - ye) <= 10 * y.std())).sum()), secs=t)
    return out
def real(name):
    import run_real as RR; X, y, j, tr, te, ex = RR.split(*RR.D.load(name)[:2]); t = time.time(); _, r = U.fit(X[tr], y[tr], "normal"); t = time.time() - t; stored = next(q for q in map(json.loads, open("results/real_paper.jsonl")) if q["dataset"] == name and q["method"] == "v2")
    for bn, B in (("widened", F.box(X[tr])), ("inputs", (X.min(0), X.max(0)))): U.emit(dict(suite="real", case=name, box=bn, n_ex=len(ex), ex_in_box=float(((X[ex] >= B[0]) & (X[ex] <= B[1])).all(1).mean()), stored_r2_ex=stored["r2_ex"], fit_secs=t, **rows(r["st"], r["m"], B, y[tr], X[te], y[te], X[ex], y[ex])))
def sim(suite, k):
    if suite == "rand": k = int(k); D = BR.draw(k); noise = BR.FIT[D["meta"]["noise_family"]]
    else: X, y, Xt, ft = BC.data(k, .01, 0); lo, hi = np.array(BC.T[k][2], float).T; Xe = np.random.default_rng(2000).uniform(hi, hi + .4 * (hi - lo), Xt.shape); D = dict(X=X, y=y, Xt=Xt, ft=ft, Xe=Xe, fe=BC.f_of(k, Xe), meta=dict(fam="classic")); noise = "normal"
    X, y, B, tru = D["X"], D["y"], F.box(D["X"]), truth(suite, k, D); rng = np.random.default_rng(0); Z = rng.uniform(*B, (20000, X.shape[1])); Z = np.r_[Z, np.where(rng.random(Z.shape) < .5, *B)]; f = U.pred(tru, Z)
    U.emit(dict(suite="truth", kind=suite, case=k, fam=D["meta"]["fam"], key=U.key(tru), sampled_dev=float(np.abs(f - y.mean()).max() / y.std()) , ival=F.mean_ival(tru, *B).tolist(), ymean=y.mean(), ysd=y.std(), **{n: F.passes(tru, B, y, cap) for n, cap in CAPS.items()}))
    t = time.time(); r = U.fit1(X, y, noise, seed=k if suite == "rand" else 0); t = time.time() - t; ok, _ = U.check(r, D["Xt"], D["ft"], 1e-6)
    U.emit(dict(suite=suite, case=k, fam=D["meta"]["fam"], recovered=ok, fit_secs=t, **rows(r["st"], r["m"], B, y, D["Xt"], D["ft"], D["Xe"], D["fe"])))
def sound(n=20000):  # finite interval => every sampled value is finite and inside it
    rng = np.random.default_rng(0); ops, fin = list(G.BITS), 0
    def draw(d):
        o = rng.choice(["x", "1"] + ops * (d > 0)); o = str(o)
        return ("x", int(rng.integers(2))) if o == "x" else ("1",) if o == "1" else (o, draw(d - 1), float(rng.normal())) if o in ("sc", "sh") else (o, *[draw(d - 1) for _ in range(2 if o in G.B else 1)])
    for _ in range(n):
        e = draw(4); lo = rng.uniform(-2, 2, 2); hi = lo + rng.uniform(0, 3, 2); iv = F.ival(e, lo, hi)
        if np.isfinite(iv).all(): fin += 1; v = G.ev(e, np.r_[rng.uniform(lo, hi, (200, 2)), [[p, q] for p in (lo[0], hi[0]) for q in (lo[1], hi[1])]], None); tol = 1e-9 * (1 + np.abs(iv).max()); assert np.isfinite(v).all() and v.min() >= iv[0] - tol and v.max() <= iv[1] + tol, (e, lo, hi, iv)
    print(f"sound on {fin} finite intervals of {n} random trees")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
