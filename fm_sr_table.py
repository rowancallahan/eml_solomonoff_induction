"""Markdown tables for notes/fm_sr.md from results/fm_{single,ode,wide}.jsonl (+ our method's rows from origin/graph-model unified_*.jsonl)."""
import json, subprocess, collections, sys
L = lambda f: [json.loads(l) for l in open(f)]
git = lambda f: [json.loads(l) for l in subprocess.run(["git", "show", f"origin/graph-model:{f}"], capture_output=True, text=True, check=True).stdout.splitlines()]
def tab(rows, rowkey, cols, ours=None):
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows: c[rowkey(r)][r["method"]].append(r["recovered"])
    print("| target | " + " | ".join(cols) + (" | ours |" if ours else " |")); print("|---" * (len(cols) + 1 + bool(ours)) + "|")
    for k, d in c.items(): print(f"| {k} | " + " | ".join(f"{sum(d[m])}/{len(d[m])}" if d[m] else "–" for m in cols) + (f" | {ours.get(k, '–')} |" if ours else " |"))
    print("| **total** | " + " | ".join(f"**{sum(sum(d[m]) for d in c.values())}/{sum(len(d[m]) for d in c.values())}**" for m in cols) + (" | |" if ours else " |"))
if __name__ == "__main__" and len(sys.argv) == 1:
    s = L("results/fm_single.jsonl"); print("### single\n"); tab(s, lambda r: r["target"], ["sisso", "gplearn", "operon", "operon_bic", "bms"], {r["target"]: f"{int(r['recovered'])}/1" for r in git("results/unified_single.jsonl")})
    o = L("results/fm_ode.jsonl"); print("\n### ODE / PDE\n"); tab(o, lambda r: r["target"], ["sindy", "sindy_fourier", "sisso", "gplearn", "operon", "operon_bic", "bms"], {r["target"]: f"{int(r['recovered'])}/1" for r in git("results/unified_ode.jsonl")})
    w = L("results/fm_wide.jsonl"); print("\n### wide (target x {rel, abs} x 3 seeds)\n"); tab(w, lambda r: r["target"], ["operon", "operon_bic", "bms"])

def figure():  # recovery rate per suite and method + our method's number where it exists
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
    S = dict(single=("results/fm_single.jsonl", 7 / 19, "ours (graph, 1 seed)"), ode=("results/fm_ode.jsonl", 8 / 8, "ours (graph, ODE only)"), wide=("results/fm_wide.jsonl", 76 / 108, "ours (graph)"))
    ms = ["sindy", "sisso", "gplearn", "operon", "operon_bic", "bms"]; fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for a, (k, (f, o, ol)) in zip(ax, S.items()):
        rows = [r for r in L(f) if r["suite"] != "pde"]; v = [(m, np.mean([r["recovered"] for r in rows if r["method"] == m])) for m in ms if any(r["method"] == m for r in rows)]
        a.bar([m for m, _ in v], [x for _, x in v], color="#257de0"); a.axhline(o, color="#f47230", ls="--", label=ol); a.set_title(k); a.tick_params(axis="x", rotation=35); a.legend(fontsize=8)
    ax[0].set_ylabel("recovered fraction"); fig.tight_layout(); fig.savefig("figures/fm_sr.png", dpi=120)
if len(sys.argv) > 1 and sys.argv[1] == "fig": figure()
