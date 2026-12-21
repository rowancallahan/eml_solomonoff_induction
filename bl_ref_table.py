"""Tables for notes/bl_ref.md from results/bl_ref_*.jsonl (same cell format as baselines_fm.lin_table / classic table)."""
import json, glob, numpy as np
def load(pat):  # last row wins per run key
    d = {}
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            if l.strip(): r = json.loads(l); d[tuple(r.get(k) for k in ("method", "regime", "target", "noise", "seed"))] = r
    return list(d.values())
Lr = load("results/bl_ref_linreg_*.jsonl"); ms = ["susier", "susier_Lp", "susier_pairs", "boom"]; regs = list(dict.fromkeys(r["regime"] for r in Lr))
print("| regime | " + " | ".join(ms) + " |\n" + "|---" * (len(ms) + 1) + "|")
for g in regs:
    def cell(m):
        q = [r for r in Lr if r["regime"] == g and r["method"] == m]
        if not q: return "–"
        it = [r["interaction"] for r in q if r["interaction"] is not None]
        return f"{sum(r['fp'] == 0 and r['missed'] == 0 for r in q)}/{len(q)}, fp {np.mean([r['fp'] for r in q]):.1f}, miss {np.mean([r['missed'] for r in q]):.1f}" + (f", int {sum(it)}/{len(it)}" if it else "") + f", R2 {np.median([r['r2_test'] for r in q]):.3f}, {np.median([r['secs'] for r in q]):.0f} s"
    print(f"| {g} | " + " | ".join(cell(m) for m in ms) + " |")
C = load("results/bl_ref_classic*.jsonl"); print("\n| method | recovered | 5% noise, seed 0 | median const. rel. err (recovered) | median R^2 | median s |\n|---|---|---|---|---|---|")
for m in ("pysr", "sissopp"):
    q = [r for r in C if r["method"] == m]; s0 = [r for r in q if r["noise"] == .05 and r["seed"] == 0]; ok = [r["const_rel_err"] for r in q if r["recovered"] and r["const_rel_err"] is not None]
    print(f"| {m} | {sum(r['recovered'] for r in q)}/{len(q)} | {sum(r['recovered'] for r in s0)}/{len(s0)} | {np.median(ok):.4f} | {np.nanmedian([r['r2'] for r in q]):.4f} | {np.median([r['secs'] for r in q]):.1f} |")
