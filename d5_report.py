"""Table + figure for the D=5 experiment (results/d5_*_D5.jsonl from vi_discrete.py) -> figures/d5_curves.png.
hard = T4a-c, T5a/b (true tree is the MAP-level tree); T5c-f: a 5-node tree beats the true tree in posterior."""
import json, glob, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

COL = dict(prior="#257de0", broad="#f47230", svi="#00b894", cem="#f2a600", reinforce="#ee7fac")
LAB = dict(prior="A prior sampling", broad="A' broad init guide", svi="B relaxed SVI", cem="C adaptive IS (fwd KL)",
           reinforce="D REINFORCE (rev KL)")
rows = [json.loads(l) for f in sorted(glob.glob("results/d5_*_D5.jsonl")) if "big" not in f for l in open(f)]
hard = lambda r: r["target"][:3] in ("T4a", "T4b", "T4c", "T5a", "T5b")
pts = collections.defaultdict(list)  # (method, set, budget) -> (unique, success, recovered, gap)
for r in rows:
    for c in r["curve"]:
        bud = {1: 1000, 8: 2500, 64: 14000}[r["kw"]["restarts"]] if r["method"] == "svi" else c["budget"]
        pts[(r["method"], "hard" if hard(r) else "T5c-f", bud)].append(
            (c["unique"], c["found_ge_true"], c["recovered"], r["true_score"] - c["best_score"]))
print("| method | set | budget | n | mean unique | found >= true | recovered | median gap (nats) |\n|" + "---|" * 8)
for k in sorted(pts, key=lambda k: (k[1], list(COL).index(k[0]), k[2])):
    a = np.array(pts[k], float)
    print(f"| {k[0]} | {k[1]} | {k[2]:g} | {len(a)} | {a[:, 0].mean():.0f} | {int(a[:, 1].sum())} | {int(a[:, 2].sum())} | {np.median(a[:, 3]):.1f} |")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for m in COL:
    ks = sorted(k for k in pts if k[0] == m and k[1] == "hard")
    if not ks: continue
    u = [np.mean([p[0] for p in pts[k]]) for k in ks]
    ax[0].plot(u, [np.mean([p[1] for p in pts[k]]) for k in ks], "o-", color=COL[m], lw=2, ms=6, label=LAB[m])
    g = [np.array([p[3] for p in pts[k]]) for k in ks]
    ax[1].plot(u, [np.median(x) for x in g], "o-", color=COL[m], lw=2, ms=6, label=LAB[m])
for a, t in zip(ax, ("search success: best found >= true tree score", "median log-posterior gap to true tree (nats)")):
    a.set_xscale("log"); a.set_xlabel("distinct trees scored exactly"); a.set_title(t, fontsize=10, loc="left")
    a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
ax[1].set_ylim(0, None); ax[0].set_ylim(-.02, 1.02)
ax[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("D=5, hard targets T4a-c, T5a/b x seeds 0-2 (15 runs/method)", fontsize=11, x=.01, ha="left")
fig.tight_layout(); fig.savefig("figures/d5_curves.png", dpi=150)
