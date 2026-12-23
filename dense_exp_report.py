"""Marks of the log-scale calibration (notes/dense_family.md). usage: python dense_exp_report.py LOG1.jsonl LOG0.jsonl
TRUE = the set comes from the dense block (840,000-840,099); both blocks weigh 1/2. Difference log - normal scale paired: the same reweighted sets in both, 4,000 draws."""
import sys, json, numpy as np
L, N = ({r["seed"]: r for r in map(json.loads, open(f))} for f in sys.argv[1:3]); S = sorted(L); assert S == sorted(N) == [*range(810_000, 810_200), *range(840_000, 840_100)] and all(L[s]["log"] and not N[s]["log"] for s in S)
b = np.array(S) >= 840_000; g = np.vstack([np.ones(300), np.random.default_rng(0).standard_exponential((4000, 300))]); w = np.where(b, g / g[:, b].sum(1)[:, None], g / g[:, ~b].sum(1)[:, None])
z = {k: np.array([R[s]["nats"] for s in S]) for k, R in (("log", L), ("normal", N))}; OLD = {5: .80, 10: .85, 20: .89}
share = lambda z, t: (w * (b & (z > t))).sum(1) / np.maximum((w * (z > t)).sum(1), 1e-12); ci = lambda x: f"{x[0]:.2f} [{np.percentile(x[1:], 10):.2f}, {np.percentile(x[1:], 90):.2f}]"
win = np.array([(r["dense_noise"] if r["nats"] > 0 else r["noise"]) == "lognormal" for r in (L[s] for s in S)]); print(f"mark 1: lognormal chosen for the winner in {win.sum()} of 300 = {win.mean():.3f} (>= .95): {'MET' if win.mean() >= .95 else 'NOT MET'}")
print("\n| lead above, nats | log scale: dense / sparse sets | share true [80%] | normal scale: dense / sparse | share true [80%] | log - normal [80%] | mark 2 | stored table |\n|---|---|---|---|---|---|---|---|")
for t in (0, 3, 5, 10, 20, 30, 50):
    a, c = share(z["log"], t), share(z["normal"], t); n = [f"{(b & (v > t)).sum()} / {(~b & (v > t)).sum()}" for v in z.values()]; few = min((v > t).sum() for v in z.values()) < 20
    print(f"| {t} | {n[0]} | {ci(a)} | {n[1]} | {ci(c)} | {ci(a - c)} | {'open' if t in OLD and few else ('MET' if abs(a[0] - c[0]) <= .05 else 'NOT MET') if t in OLD else ''} | {OLD.get(t, '')} |")
d = z["log"] - z["normal"]; print(f"\nlead on the log scale minus normal scale, nats: median {np.median(d):+.2f}, 10th to 90th percentile {np.percentile(d, 10):+.1f} to {np.percentile(d, 90):+.1f}; the winner changes in {((z['log'] > 0) != (z['normal'] > 0)).sum()} of 300")
