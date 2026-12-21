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
if __name__ == "__main__":
    s = L("results/fm_single.jsonl"); print("### single\n"); tab(s, lambda r: r["target"], ["sisso", "gplearn", "operon", "operon_bic", "bms"], {r["target"]: f"{int(r['recovered'])}/1" for r in git("results/unified_single.jsonl")})
    o = L("results/fm_ode.jsonl"); print("\n### ODE / PDE\n"); tab(o, lambda r: r["target"], ["sindy", "sindy_fourier", "sisso", "gplearn", "operon", "operon_bic", "bms"], {r["target"]: f"{int(r['recovered'])}/1" for r in git("results/unified_ode.jsonl")})
    w = L("results/fm_wide.jsonl"); print("\n### wide (target x {rel, abs} x 3 seeds)\n"); tab(w, lambda r: r["target"], ["operon", "operon_bic", "bms"])
