"""Test of smc.py on cases small enough to enumerate; marks in notes/final_stage.md.      python smc_check.py DIR base|weak|exp|tune M STEPS     (tune: the case used to choose M and STEPS, no mark)"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, collections; H = os.path.dirname(os.path.abspath(__file__)); src = open(H + "/verify_small.py").read().split("# ================ B.")[0]; line = [l for l in src.splitlines() if l.startswith("rng = ")][0]; case = sys.argv[2]
Y = dict(base="3 + .6 * X[:, 0] * X[:, 1] + .6 * rng.standard_normal(30)", weak="3 + .3 * X[:, 0] + .9 * rng.standard_normal(30)", exp="np.exp(.2 + .5 * X[:, 0] - .4 * X[:, 1] ** 2) + .1 * rng.standard_normal(30)", tune="2 + .8 * np.log(X[:, 0]) + .4 * X[:, 1] + .3 * rng.standard_normal(30)")[case]
exec(src.replace(line, f"rng = np.random.default_rng({7 if case == 'tune' else 1}); X = rng.uniform([.5, .6], [2., 3.], (30, 2)); y = {Y}; y = y - min(0, y.min() - .05)"))
sys.path[:0] = [sys.argv[1], H]; import infer, smc; R8 = 8
f, _ = infer.fast(X, y, seed=0); F = sorted(f.finite(), key=lambda s: -s.lp); m = smc.Smc(X, y); m.extra = [z for s in F[:30] for z in s.items()]; m.build()
rep = lambda e: m.rep.get(infer.fkey(infer.ev(e, m.Pf, None)), e); G1 = {(g[0], tuple(sorted(map(rep, g[1]), key=repr))) for g in own if np.isfinite(own[g])}; lp = {g: m.score(*g).lp for g in G1}; Zx = logsumexp(list(lp.values())); P = {g: np.exp(v - Zx) for g, v in lp.items()}; top = sorted(P, key=P.get)[:-13:-1]
key = lambda s: (s.top, s.trees); found = {key(s) for s in F}; Zf = logsumexp([m.score(*key(s)).lp for s in F]); print(f"{case}: {len(P)} graphs, log Z of them {Zx:.3f}; search found {len(F)} finite graphs")
for space in ("enumerated only", "all graphs"):
    m.allow = set(P) if space[0] == "e" else None; t = time.time(); Q = [smc.smc(m, int(sys.argv[3]), int(sys.argv[4]), seed=s) for s in range(R8)]; t = time.time() - t
    Z = np.exp(np.array([z for _, z, _ in Q]) - Zx); sd = Z.std(ddof=1) / Z.mean(); W = Z / Z.sum(); fin = {id(s) for s in m.finite({id(s): s for S, _, _ in Q for s in S}.values())}  # every run weighs as its Z
    C = [collections.Counter(map(key, S)) for S, _, _ in Q]; M = sum(C[0].values()); n = np.array([sum(c[g] for g in P) / M for c in C]); T = W @ n; share = lambda g: sum(w * c[g] / M for w, c in zip(W, C)) / T
    se = lambda g: np.sqrt((R8 / (R8 - 1) * ((W * (np.array([c[g] / M for c in C]) - share(g) * n)) ** 2).sum())) / T; z = [(share(g) - P[g]) / max(se(g), 1e-9) for g in top]; tv = sum(abs(share(g) - P[g]) for g in P) / 2
    print(f"## {space}: {t:.0f} s, {np.mean([len(b) for _, _, b in Q]):.0f} temperatures\n  Z / exact sum of the enumerated graphs: mean {Z.mean():.3f}, relative sd of one run {sd:.3f}, runs {np.round(Z, 2)}\n  largest |z| of the 12 best {max(map(abs, z)):.1f}; total variation {tv:.4f}")
    if space[0] == "a":
        a = np.array([sum(id(s) in fin for s in S) / M for S, _, _ in Q]); miss = 1 - np.exp(Zf - Zx) / (Z.mean() * (W @ a)); r = 1 - np.exp(Zf - Zx) / (Z * a); out = W @ np.array([sum(id(s) in fin and key(s) not in found for s in S) / M for S, _, _ in Q]) / (W @ a)
        b = key(F[0]); print(f"  enumerated share: exact sum / Z {1 / Z.mean():.3f}, particles {T:.3f}\n  missing mass: 1 - found / Z {miss:.3f} (runs {r.min():.2f} to {r.max():.2f}), particles {out:.3f}\n  best of search {b}: renormalised {np.exp(F[0].lp - logsumexp([s.lp for s in F])):.3f}, exp(lp) / Z {np.exp(m.score(*b).lp - Zx) / Z.mean() / (W @ a):.3f}")
    print("\n".join(f"    {P[g]:.4f} {share(g):.4f} error {se(g):.4f} {g}" for g in top), flush=True)
