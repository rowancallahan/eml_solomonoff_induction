"""How far can "no sparse law here" be trusted at a given lead of the dense hypothesis (nats, against the log sum over the scored graphs)? usage: python dense_curve.py [2] -> table; results/dense_curve.json for the figure
Sets: the sparse family 810,000-810,199 (results/dense_family.json) and the dense block 840,000-840,099 (results/dense_block/*.jsonl), a331ec8. TRUE = the set comes from the dense block. Both blocks count with weight 1/2 (as the prior odds 1 : 1).
Second reading: a sparse-family set counts as dense too if at least a quarter of its inputs act (terms / p >= 1/4 and more than 8 terms)."""
import json, glob, numpy as np
c = lambda v: 1. if v is None else min(1., v)
A = [dict(seed=r["seed"], z=r["gz"], few=r["lin"] <= 8, many=r["lin"] > 8 and r["lin"] / r["p"] >= .25, dense=False, ours=r["map"], d=r["dense"], cell=r["cell"]) for r in json.load(open("results/dense_family.json"))]
Q = [json.loads(l) for f in sorted(glob.glob("results/dense_block/*.jsonl")) for l in open(f)]; assert len(A) == 200 and len({r["seed"] for r in Q}) == len(Q) == 100
if "2" in __import__("sys").argv:  # patches/dense2.patch: both noise models where y > 0 (14 sets refitted, results/dense_both_noise.jsonl)
    N = {r["seed"]: r for r in map(json.loads, open("results/dense_both_noise.jsonl"))}; assert len(N) == 14; A = [a | dict(z=N[a["seed"]]["nats"], ours=min(1., N[a["seed"]]["eq"]), d=min(1., N[a["seed"]]["dense"])) if a["seed"] in N else a for a in A]
B = [dict(seed=r["seed"], z=r["dense_lev"] - r["logZ"], few=False, many=False, dense=True, ours=c(r["ours"][0]), d=c(r["dense"][0]), ridge=c(r["ridge"][0]), lasso=c(r["lasso"][0]), cell=r["cell"]) for r in Q]
if "2" in __import__("sys").argv: B = [b | dict(z=N[b["seed"]]["nats"], ours=min(1., N[b["seed"]]["eq"]), d=min(1., N[b["seed"]]["dense"])) if b["seed"] in N else b for b in B]
def share(lo, hi, second=False, W=None):  # weighted share of true statements among sets with lo < z <= hi; 80% interval by reweighting the sets
    R = A + B; rng = np.random.default_rng(0); g = np.vstack([np.ones(len(R)), rng.standard_exponential((4000, len(R)))]); k = np.array([lo < r["z"] <= hi for r in R]); t = np.array([r["dense"] or second and r["many"] for r in R]); b = np.array([r["dense"] for r in R]); w = np.where(b, g / g[:, b].sum(1)[:, None], g / g[:, ~b].sum(1)[:, None]); s = (w * (k & t)).sum(1) / np.maximum((w * k).sum(1), 1e-12); return float(s[0]), float(np.percentile(s[1:], 10)), float(np.percentile(s[1:], 90)), int((k & b).sum()), int((k & ~b).sum())
if __name__ == "__main__":
    print("| lead above, nats | dense block sets (of 100) | sparse family sets (of 200) | of them <= 8 terms | share true [80%] | second reading |\n|---|---|---|---|---|---|"); out = []
    for t in (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50): s = share(t, 1e9); u = share(t, 1e9, True); print(f"| {t} | {s[3]} | {s[4]} | {sum(r['z'] > t and r['few'] for r in A)} | {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] | {u[0]:.2f} |"); out.append(dict(t=t, true=s, second=u))
    print("\n| lead between | dense block | sparse family | share true [80%] |\n|---|---|---|---|"); E = [-1e9, -50, -20, -10, -5, 0, 3, 6, 10, 20, 1e9]; bins = []
    for a, b in zip(E, E[1:]): s = share(a, b); bins.append(dict(a=a, b=b, s=s)); print(f"| {a:.0f} to {b:.0f} | {s[3]} | {s[4]} | {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] |".replace("-1000000000", "-inf").replace("1000000000", "inf"))
    print("\n| dense block, cell | sets | equation | dense | more evidence | ridge | lasso | dense wins | > 5 | > 10 |\n|---|---|---|---|---|---|---|---|---|---|")
    for g in ("DXS", "D", "X", "S"): R = [r for r in B if r["cell"] in g]; m = lambda f: np.mean([f(r) for r in R]); print(f"| {g} | {len(R)} | {m(lambda r: r['ours']):.3f} | {m(lambda r: r['d']):.3f} | {m(lambda r: r['d'] if r['z'] > 0 else r['ours']):.3f} | {m(lambda r: r['ridge']):.3f} | {m(lambda r: r['lasso']):.3f} | {sum(r['z'] > 0 for r in R)} | {sum(r['z'] > 5 for r in R)} | {sum(r['z'] > 10 for r in R)} |")
    import sys; sys.path.append("audit"); import posterior as P
    for n in ("ridge", "lasso"): d = np.array([r[n] - (r["d"] if r["z"] > 0 else r["ours"]) for r in B]); print("more evidence against", n, "|", P.show(P.error(d), "error", .8))
    json.dump(dict(above=out, bins=bins, sparse=[(r["z"], r["few"]) for r in A], dense=[r["z"] for r in B]), open(f"results/dense_curve{'2' * ('2' in sys.argv)}.json", "w"))
