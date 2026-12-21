"""figures/unified_recovery.png: left = 40 classic equations x methods (runs of 6); right = suite totals (fraction recovered, k/n)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import bench_classic as BC
L = lambda f: [json.loads(l) for l in open(f)]
CM = {"ours": "unified_classic", "macro": "classic_macro", "pure-EML wide": "classic_wide", "SINDy": "classic_sindy", "SINDy-PI": "classic_sindy_pi", "gplearn": "classic_gplearn"}
D = {m: L(f"results/{f}.jsonl") for m, f in CM.items()}; names = list(BC.T)
H = np.array([[np.mean([r["recovered"] for r in D[m] if r["target"] == n]) for m in CM] for n in names])
SUITES = {  # suite: {method: (recovered, total)}
    "sanity": {"ours": "unified_sanity"}, "classic (240)": {m: f for m, f in CM.items()}, "wide (108)": {"ours": "unified_wide", "enumeration": "wide_enum", "gplearn": "wide_gplearn"},
    "autofe (30)": {"ours": "unified_autofe"}, "single (19)": {"ours": "unified_single"}, "ODE rhs (8)": {"ours": "unified_ode"}, "deep": {"ours": "unified_deep"}}
cols = ["ours", "macro", "pure-EML wide", "enumeration", "SINDy", "SINDy-PI", "gplearn"]
S = np.full((len(SUITES), len(cols)), np.nan); T = {}
for i, (s, ms) in enumerate(SUITES.items()):
    for m, f in ms.items():
        R = L(f"results/{f}.jsonl"); k = sum(r.get("recovered", r.get("passed")) for r in R); S[i, cols.index(m)] = k / len(R); T[i, cols.index(m)] = f"{k}/{len(R)}"
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 11), gridspec_kw=dict(width_ratios=[6, 7]))
a.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(names)):
    for j in range(len(CM)): a.text(j, i, f"{round(6 * H[i, j])}", ha="center", va="center", fontsize=8, color="white" if H[i, j] > .6 else "black")
a.set_xticks(range(len(CM)), [f"{m}\n{int(round(6 * H[:, j].sum()))}/240" for j, m in enumerate(CM)], fontsize=8); a.set_yticks(range(len(names)), names, fontsize=7); a.set_title("classic: recovered of 6 runs", fontsize=10)
im = b.imshow(S, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for (i, j), t in T.items(): b.text(j, i, t, ha="center", va="center", fontsize=8, color="white" if S[i, j] > .6 else "black")
b.set_xticks(range(len(cols)), cols, fontsize=8, rotation=30); b.set_yticks(range(len(SUITES)), list(SUITES), fontsize=9); b.set_title("suite totals (blank = not run; baselines branch adds Operon/BMS/autofeat/TabPFN)", fontsize=9)
fig.colorbar(im, ax=b, shrink=.4, label="fraction recovered"); fig.tight_layout(); fig.savefig("figures/unified_recovery.png", dpi=130)
