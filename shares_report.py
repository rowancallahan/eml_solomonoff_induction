"""New shares of the "many small effects" line for w = 1/2, by the rule in notes/together.md. usage: python shares_report.py"""
import json, glob, numpy as np
T = (0, 5, 10, 20, 30, 50); A = dict(normal=glob.glob("results/together/half.jsonl"), log=glob.glob("results/together/log-half-*.jsonl")); P = {}
for n, f in A.items():
    R = [json.loads(l) for g in f for l in open(g)]; R = {r["seed"]: r for r in R}; assert sorted(R) == [*range(810_000, 810_200), *range(840_000, 840_100)] and all(r["log"] == (n == "log") for r in R.values()), (n, len(R))
    D, E = (np.array([r["nats"] for s, r in R.items() if (s >= 840_000) == b]) for b in (True, False)); p = []; c = lambda k, w: np.mean([min(1., r["dense" if w and r["nats"] > 0 else "eq"]) for s, r in R.items() if (s >= 840_000) == k])
    for t in T: d, e = (D > t).mean(), (E > t).mean(); m = (D > t).sum() + (E > t).sum(); p.append(d / (d + e) if m >= 20 else p[-1]); print(f"| {n} | > {t} | {(D > t).sum()} of 100, {(E > t).sum()} of 200 | {f'{d / (d + e):.3f}' if m else '-'} | {p[-1]:.3f} |")
    P[n] = p; print(f"{n}: error equation -> winner: short law {c(False, 0):.3f} -> {c(False, 1):.3f}, many small effects {c(True, 0):.3f} -> {c(True, 1):.3f}")
print("RIGHT =", tuple((t, round(min(.95, P["normal"][i], P["log"][i]), 2)) for i, t in reversed([*enumerate(T)])))
