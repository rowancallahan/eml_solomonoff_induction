"""Fast-path checks outside the headline path (notes/fast_path.md). usage: python bench_fast.py SUITE > results/fast_SUITE.jsonl  (SHARD=k/n)
  odd (bench_odd.py truths), deep / hard (classic, all targets / the 7 hard ones, deep moves in the expanded phase), fullcheck (fast path vs a full v2 run on linreg)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, time, itertools, numpy as np
from scipy.special import logsumexp
import graph_eml as G
from bench_unified import emit, shard, key, pred, row

def odd(names=None, seeds=(0, 1)):
    """bench_odd.py (from bl-tabpfn): p = 10, N = 1000, 5% noise, train on the lower 70% of every range; recovery on the noiseless train box, R2 on the upper 30%."""
    import bench_odd as BO
    for name, seed in shard(itertools.product(names or list(BO.TRUTHS), seeds)):
        D = BO.sim(name, seed); ext = lambda g, out: dict(ext_r2=float(1 - np.mean((pred(g["st"], D["Xe"]) - D["fe"]) ** 2) / np.var(D["fe"])))
        row("odd", D["X"], D["y"], "normal", D["Xg"], D["fg"], 1e-6, dict(target=name, seed=seed, p=10), ext, seed=seed)

def deep(names=None, seeds=(0, 1, 2), lvls=(.01, .05), suite="deep"):
    """Classic suite (all 40 targets by default) with the deep moves (deep_moves.MOVES) in the fast path's expanded phase."""
    import bench_classic as BC, deep_moves as DM
    for name, lvl, seed in shard(itertools.product(names or list(BC.T), lvls, seeds)):
        X, y, Xg, fg = BC.data(name, lvl, seed); row(suite, X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed, mv=DM.MOVES)
def hard(names=None):  # the 7 hard classic targets of notes/deep_search.md
    import deep_moves as DM; deep(names or list(DM.TRUTH), suite="hard")
def fullcheck(names=None, seeds=(0,)):
    """What the truncation misses: on each linreg regime, the fast path vs a full v2 run (all moves, 40 sweeps, no early stop) on the same data.
    added_mass = posterior mass of the states only the full run scored, among all states either run scored (added_deep_mass: those with a non-shallow root)."""
    import bench_linreg as BL
    for name, seed in shard(itertools.product(names or list(BL.REGIMES), seeds)):
        X, y, *_ = BL.sim(seed=seed, **BL.REGIMES[name]); t = time.time(); mf, _ = G.fast(X, y, chains=2, seed=seed); tf = time.time() - t; m2, _ = G.run(X, y, chains=2, seed=seed)
        lz = lambda C: logsumexp([s.lp for s in C if np.isfinite(s.lp)]); bf, b2 = (max(m.cache.values(), key=lambda s: s.lp) for m in (mf, m2)); new = [s for k, s in m2.cache.items() if k not in mf.cache]
        emit(dict(suite="fullcheck", regime=name, seed=seed, fast_key=key(bf)[:200], full_key=key(b2)[:200], same_map=key(bf) == key(b2), full_minus_fast_lp=round(b2.lp - bf.lp, 2),
                  added_mass=float(np.exp(lz(new) - np.logaddexp(lz(mf.cache.values()), lz(new)))) if new else 0., added_deep_mass=float(np.exp(lz(dn) - np.logaddexp(lz(mf.cache.values()), lz(new)))) if (dn := [s for s in new if not all(map(G.shallow, s.trees))]) else 0., deep_mass_estimate=mf.deep_mass, fast_secs=round(tf, 1), full_secs=round(time.time() - t - tf, 1)))

def gap(deep="0"):
    """The 9 search misses of graph-ablation notes/score_gap_other.md (truth not in the pool): wide abs noise normal(th; sig) / G m1 m2 (1/r2 - 1/r1) seeds 0-2,
    Coulomb seeds 0, 1; classic Doppler 5% seed 2. deep = "1": deep moves in the expanded phase."""
    import bench_wide as BW, bench_classic as BC, deep_moves as DM
    W = [("I.6.2 normal(th; sig)", s) for s in (0, 1, 2)] + [("I.13.12 G m1 m2 (1/r2 - 1/r1)", s) for s in (0, 1, 2)] + [("I.12.2 Coulomb q1 q2/(4 pi eps r^2)", s) for s in (0, 1)]
    kw = dict(mv=DM.MOVES) if deep[0] == "1" else {}
    for name, seed in shard(W + [("Doppler f0 c/(c - v)", 2)]):
        if "Doppler" in name: X, y, Xg, fg = BC.data(name, .05, seed); row("gap", X, y, "normal", Xg, fg, 1e-6, dict(target=name, seed=seed, deep=deep[0]), seed=seed, **kw)
        else: X, y, Xg, fg = BW.data(name, "abs", seed); row("gap", X, y, "normal", Xg, fg, 1e-8, dict(target=name, seed=seed, deep=deep[0]), seed=seed, **kw)

def ablate(variant="full"):
    """Classic suite with graph_eml.deep in the expanded phase. variant: full (v2 moves + deep), noedit (edit removed), flip (wrap reduced to the exp-top flip), both."""
    import bench_classic as BC; v = variant[0] if isinstance(variant, list) else variant; M = dict(G.MOVES)
    G.Model.flip = lambda s, ch: ch.mh(s.state(1 - ch.st.top, ch.st.items()), 0.) if 1 - ch.st.top in s.tops else None
    if v in ("noedit", "both"): M.pop("edit")
    if v in ("flip", "both"): M = {("flip" if k == "wrap" else k): w for k, w in M.items()}
    for name, lvl, seed in shard(itertools.product(list(BC.T), (.01, .05), (0, 1, 2))):
        X, y, Xg, fg = BC.data(name, lvl, seed); row("ablate_" + v, X, y, "normal", Xg, fg, 1e-6, dict(target=name, lvl=lvl, seed=seed, p=X.shape[1]), seed=seed, mv=M)

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
