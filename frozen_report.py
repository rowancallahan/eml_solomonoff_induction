"""The frozen test (seeds 770,000-779,999): base 39e780c against new f258d6a, results/synth_frozen_{0..3}.jsonl"""
import json, numpy as np
R = [json.loads(l) for k in range(4) for l in open(f"results/synth_frozen_{k}.jsonl")]; A, B = ({r["seed"]: r for r in R if r["arm"] == a} for a in ("base", "new")); S = sorted(A); assert len(R) == 400 and len(S) == 200 and A.keys() == B.keys() and all(A[s]["F"] == B[s]["F"] for s in S)
v = lambda R, T, k: np.array([R[s][k] for s in T], float); rng = np.random.default_rng(0); sec = lambda R, T: np.median(v(R, T, "secs") / v(R, T, "F"))
print("failed", {a: [(s, r["status"][-150:]) for s, r in X.items() if r["status"] != "ok"] for a, X in (("base", A), ("new", B))})
print("| group | n | right | gained, lost | numeric | MSE in | MSE ex | MAE in | MAE ex | size | median s |\n|" + "---|" * 11)
G = {g: [s for s in S if A[s]["group"] == g] for g in ("classic", "rand", "wide", "nested")}; G["wide: p >= 100, N <= 200"] = [s for s in G["wide"] if (B if B[s]["status"] == "ok" else A)[s]["N"] <= 200]
for k in ("lin", "pair", "one", "law"): G["wide " + k] = [s for s in G["wide"] if ("lin", "pair", "one", "law")[s % 4] == k]
G["all"] = S
for g, T in G.items():
    d = lambda k, f=".4f": f"{v(A, T, k).mean():{f}} -> {v(B, T, k).mean():{f}}"; r = v(B, T, "right") - v(A, T, "right")
    print(f"| {g} | {len(T)} | {v(A, T, 'right').sum():.0f} -> {v(B, T, 'right').sum():.0f} | +{(r > 0).sum()} -{(r < 0).sum()} | {v(A, T, 'numeric').sum():.0f} -> {v(B, T, 'numeric').sum():.0f} | " + " | ".join(d(k) for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {d('size', '.1f')} | {sec(A, T):.0f} -> {sec(B, T):.0f} |")
for g in ("all", "wide"):
    for k in ("mse_in", "mse_ex", "mae_in", "mae_ex"):
        a, b = v(A, G[g], k), v(B, G[g], k); i = rng.integers(0, len(a), (10000, len(a))); q = 1 - b[i].mean(1) / a[i].mean(1); print(g, k, f"reduction {1 - b.mean() / a.mean():.1%}, 90% interval {np.quantile(q, .05):.1%} .. {np.quantile(q, .95):.1%}; draws better {(b < a - 1e-4).sum()}, worse {(b > a + 1e-4).sum()}")
