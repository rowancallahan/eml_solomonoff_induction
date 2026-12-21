"""Benchmarks for the single graph model v2 (graph_eml.py). usage: python bench_unified.py SUITE [names...] > results/v2_SUITE.jsonl
  check13: steps 1-3 numeric check (truth outscores the old graph model's MAP under the new posterior, Normal noise)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, itertools, numpy as np
import graph_eml as G
x = ("x", 0); LNC = ("ln", ("sh", x))
def emit(row): print(json.dumps(row, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)

def check13():
    """allometric, Michaelis-Menten, Arrhenius (bench_classic truths, 1% noise, seed 0): truth = pipeline's form; old = the old graph MCMC's MAP
    (notes/single_graph_posterior.md). The old Michaelis-Menten MAP has two copies of ln(x + c): best over all pairs of grid starts."""
    import bench_classic as BC
    C = {"allometric 3.4 M^0.75": ((1, [("ln", x)]), (0, [("sqrt", x), x])), "Michaelis-Menten 2 S/(0.5 + S)": ((1, [("ln", ("sh", ("inv", x)))]), (0, [LNC, LNC])),
         "Arrhenius 5 exp(-4/T)": ((1, [("inv", x)]), (0, [("ln", ("sh", ("cube", x)))]))}
    for name, (tr, old) in C.items():
        X, y, _, _ = BC.data(name, .01, 0); m = G.Model(X, y); a = m.state(tr[0], [(e, None) for e in tr[1]]); V = [th for _, th in G.variants(LNC, X)]
        lo = max(m.fit(0, (LNC, LNC), np.r_[t1, t2])[0] for t1 in V for t2 in V if t1 < t2) + m.lprior(0, (LNC, LNC)) if old[1][0] == LNC else m.state(old[0], [(e, None) for e in old[1]]).lp
        emit(dict(suite="check13", target=name, truth_lp=round(a.lp, 2), old_map_lp=round(lo, 2), truth_minus_old=round(a.lp - lo, 2), truth_fit=a.v.tolist()))
        assert a.lp > lo, name

if __name__ == "__main__":
    globals()[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
