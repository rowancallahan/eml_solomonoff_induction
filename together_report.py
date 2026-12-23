"""The three candidate changes together, w = .115 against 1/2 (marks: notes/together.md). usage: python together_report.py"""
import sys, json, numpy as np; sys.path.append("audit"); import posterior as P
H, N, O = ({r["seed"]: r for r in map(json.loads, open(f))} for f in ("results/together/half.jsonl", "results/together/now.jsonl", "results/dense3/log0-runner-7.jsonl")); S = sorted(H); assert S == sorted(N) == sorted(O) == [*range(810_000, 810_200), *range(840_000, 840_100)]
assert {r["theta"] for r in H.values()} == {"[0,0.5,1,1]"} and {r["theta"] for r in N.values()} == {"[0,0,1,1]"}
b = np.array(S) >= 840_000; g = np.vstack([np.ones(300), np.random.default_rng(0).standard_exponential((4000, 300))]); w = np.where(b, g / g[:, b].sum(1)[:, None], g / g[:, ~b].sum(1)[:, None]); c = lambda v: min(1., v) if v == v else 1.
z = {n: np.array([R[s]["nats"] for s in S]) for n, R in (("half", H), ("now", N), ("host 7", O))}; share = lambda z, t: (w * (b & (z > t))).sum(1) / np.maximum((w * (z > t)).sum(1), 1e-12); ci = lambda x: f"{x[0]:.2f} [{np.percentile(x[1:], 10):.2f}, {np.percentile(x[1:], 90):.2f}]"
RIGHT = {0: .71, 5: .78, 10: .82, 20: .85, 30: .90, 50: .90}
print("| lead above, nats | printed | w = 1/2: dense / sparse sets | share true [80%] | mark | w = .115 here | share true [80%] | difference [80%] |\n|---|---|---|---|---|---|---|---|")
for t, q in RIGHT.items():
    a, d = share(z["half"], t), share(z["now"], t); n = [f"{(b & (z[k] > t)).sum()} / {(~b & (z[k] > t)).sum()}" for k in ("half", "now")]; print(f"| {t} | {q:.2f} | {n[0]} | {ci(a)} | {('open' if (z['half'] > t).sum() < 20 else 'MET' if abs(a[0] - q) <= .05 else 'NOT MET') if t in (5, 10, 20) else ''} | {n[1]} | {ci(d)} | {ci(a - d)} |")
E = {n: {k: np.array([c(R[s][k]) if k != "win" else c(R[s]["dense" if R[s]["nats"] > 0 else "eq"]) for s in S]) for k in ("eq", "win")} for n, R in (("half", H), ("now", N), ("host 7", O))}
print("\n| sets | to dense | to equation | equation differs | repeat (w = .115 on two hosts): winner / equation error differ | equation .115 -> 1/2 | winner .115 -> 1/2 |\n|---|---|---|---|---|---|---|")
for n, m in (("sparse", ~b), ("dense", b)): x, y, o = (z[k][m] > 0 for k in ("half", "now", "host 7")); print(f"| {n}, {m.sum()} | {(x & ~y).sum()} | {(~x & y).sum()} | {sum(H[s]['key'] != N[s]['key'] for s, i in zip(S, m) if i)} | {(y != o).sum()} / {(np.abs(E['now']['eq'][m] - E['host 7']['eq'][m]) > 1e-6).sum()} | {E['now']['eq'][m].mean():.3f} -> {E['half']['eq'][m].mean():.3f} | {E['now']['win'][m].mean():.3f} -> {E['half']['win'][m].mean():.3f} |")
print()
for n, m in (("sparse", ~b), ("dense", b)):
    for k in ("eq", "win"): print(f"improvement by w = 1/2, {n}, {k} |", P.show(P.error(E["now"][k][m] - E["half"][k][m]), "error", .8), "| repeat, host 7 - here |", P.show(P.error(E["host 7"][k][m] - E["now"][k][m]), "error", .8))
