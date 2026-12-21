"""Reads results/linreg_ours_v1.jsonl -> figures/linreg_v1.png and the results table (printed as markdown)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open("results/linreg_ours_v1.jsonl")]; P = (100, 500, 1000); PR = ("bb", "bbp", "poisson")
sel = lambda p, pr: [r for r in R if r["p"] == p and r["prior"] == pr]; m = lambda v: float(np.mean(v))
rows = []
for p in P:
    for pr in PR:
        r = sel(p, pr); rows.append(f"| {p} | {pr} | {sum(x['recovered'] for x in r)}/5 | {sum(x['exact'] for x in r)}/5 | {m([x['tp'] for x in r]):.1f}/{r[0]['k']} | {m([x['fp'] for x in r]):.1f} | {m([x['missed'] for x in r]):.1f} | "
                    f"{max(x['max_err'] for x in r):.3f} | {m([x['wall'] for x in r]):.1f} | {m([x['conv_iter'] for x in r]):.0f} |")
    r = sel(p, "bb")
    for nm in ("lasso", "oracle"):
        rows.append(f"| {p} | {nm} | {sum(x[nm].get('recovered', x[nm]['fp'] == 0 and x[nm]['missed'] == 0) for x in r)}/5 | {sum(x[nm]['fp'] == 0 and x[nm]['missed'] == 0 for x in r)}/5 | {m([x[nm]['tp'] for x in r]):.1f}/{r[0]['k']} | "
                    f"{m([x[nm]['fp'] for x in r]):.1f} | {m([x[nm]['missed'] for x in r]):.1f} | {max(x[nm]['max_err'] for x in r):.3f} | {m([x[nm].get('wall', 0) for x in r]):.1f} | - |")
print("| p | method | recovered (exact support & 3 sd) | exact support | TP | FP | missed | max coef err | wall s | iters to conv |\n|---|---|---|---|---|---|---|---|---|---|"); print("\n".join(rows))
fig, ax = plt.subplots(1, 3, figsize=(15, 4)); col = dict(bb="C0", bbp="C2", poisson="C3")
for pr in PR:
    ax[0].plot(P, [m([x["fp"] for x in sel(p, pr)]) for p in P], "o-", c=col[pr], label=f"MCMC {pr}")
    ax[1].plot(P, [m([x["wall"] for x in sel(p, pr)]) for p in P], "o-", c=col[pr], label=f"MCMC {pr}")
ax[0].plot(P, [m([x["lasso"]["fp"] for x in sel(p, "bb")]) for p in P], "s--", c="k", label="LassoCV"); ax[0].set(xscale="log", xlabel="p", ylabel="mean false positives", title="False positives (misses were 0 for all)"); ax[0].legend()
ax[1].plot(P, [m([x["lasso"]["wall"] for x in sel(p, "bb")]) for p in P], "s--", c="k", label="LassoCV"); ax[1].set(xscale="log", yscale="log", xlabel="p", ylabel="wall s / run", title="Wall time"); ax[1].legend()
for p, c in zip(P, ("C0", "C1", "C2")):
    for r in sel(p, "bb")[:3]: ax[2].plot(np.linspace(0, 1, len(r["trace"])), np.array(r["trace"]) - r["trace"][-1], c=c, alpha=.6, label=f"p={p}" if r["seed"] == 0 else None)
ax[2].set(ylim=(-300, 30), xlabel="fraction of run", ylabel="log posterior - final", title="Convergence from greedy-1 start (bb)"); ax[2].legend()
plt.tight_layout(); plt.savefig("figures/linreg_v1.png", dpi=130)
