"""Figures for the wide EML benchmark: recovery per target x method, and one example posterior over formulas."""
import json, collections, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import bench_wide as BW, wide_eml as W

METHODS = [("enum", "wide EML, enumeration", "#257de0"), ("svi", "wide EML, SVI proposals", "#f47230"),
           ("enum_nomono", "pure-EML library only", "#00b894"), ("gplearn", "gplearn", "#f2a600")]
rec = collections.defaultdict(list)
for m, _, _ in METHODS:
    for l in open(f"results/wide_{m}.jsonl"):
        r = json.loads(l); rec[r["target"], m].append(r["recovered"])
names = list(BW.T)
fig, ax = plt.subplots(figsize=(8, 9)); h = 0.2
for j, (m, lab, c) in enumerate(METHODS):
    v = [np.mean(rec[n, m]) if rec[n, m] else np.nan for n in names]
    ax.barh(np.arange(len(names)) + (j - 1.5) * h, v, h * 0.9, color=c, label=lab)
ax.set_yticks(range(len(names)), [n + ("" if BW.T[n][2] else "  (not representable)") for n in names], fontsize=8)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("exact recovery rate (2 noise levels x 3 seeds)")
ax.legend(loc="lower right", fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#ddd", lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig("figures/wide_recovery.png", dpi=130)

# example posterior: function-level mass of the top formulas for one dataset
name, noise, seed = "Gaussian exp(-x^2/2)", "abs", 1
X, y, _, _ = BW.data(name, noise, seed); lib = W.library(X, 3, 3); post, _ = W.posterior(X, y, lib)
seen, rows = set(), []
for e in post:
    if e["fkey"] not in seen:
        seen.add(e["fkey"]); rows.append((e["fmass"], f'[{e["link"]}] ' + str(W.to_sympy(e, lib, 1)).replace("x1", "x")))
    if len(rows) == 8: break
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(range(len(rows)), [r[0] for r in rows], 0.6, color="#257de0")
ax.set_yticks(range(len(rows)), [r[1][:70] for r in rows], fontsize=8); ax.invert_yaxis()
for i, r in enumerate(rows): ax.text(r[0] + 0.005, i, f"{r[0]:.2f}", va="center", fontsize=8)
ax.set_xlabel("posterior mass (summed over formulas computing the same function)")
ax.set_title(f"Posterior over formulas (wide EML, enumeration): y = exp(-x^2/2) + N(0, 0.05^2), seed {seed}", fontsize=9)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("figures/wide_posterior.png", dpi=130)

# markdown table: recovered / 6 per target and method, median seconds
print("| target | " + " | ".join(lab for _, lab, _ in METHODS) + " |\n|---|" + "---|" * len(METHODS))
secs = collections.defaultdict(list)
for m, _, _ in METHODS:
    for l in open(f"results/wide_{m}.jsonl"): r = json.loads(l); secs[m].append(r["secs"])
for n in names:
    print(f"| {n}{'' if BW.T[n][2] else ' (n.r.)'} | " + " | ".join(f"{sum(rec[n, m])}/{len(rec[n, m])}" for m, _, _ in METHODS) + " |")
print("| total | " + " | ".join(f"{sum(sum(rec[n, m]) for n in names)}/{sum(len(rec[n, m]) for n in names)}" for m, _, _ in METHODS) + " |")
print("| median s/run | " + " | ".join(f"{np.median(secs[m]):.1f}" for m, _, _ in METHODS) + " |")
