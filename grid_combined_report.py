"""Paired table: combined version (results/grid_combined_*.jsonl) vs speed 0de6748 (grid_v2new_*.jsonl on origin/additive-regress), same runs, same budget. usage: python grid_combined_report.py
MSE / MAE relative to the training median; no answer, a non-finite prediction or an error above 1 counts as 1. recovered = the suite's check, within 120 reference seconds."""
import json, glob, subprocess, numpy as np
def ref(s): p = subprocess.run(["git", "show", f"origin/additive-regress:results/grid_v2new_{s}.jsonl"], capture_output=True, text=True); return [json.loads(l) for l in p.stdout.splitlines()]
K = lambda r: (r["case"], r["seed"]); cap = lambda r, c: min(r.get(c, 1.), 1.) if r["status"] == "ok" else 1.; rec = lambda r: r["exact"] and r["secs"] <= 120
print("| suite | n | recovered v2 / new | gained | lost | " + " | ".join(f"{m} {w} v2 / new" for w in ("in", "ex") for m in ("MSE", "MAE")) + " | no answer | s |\n|" + "---|" * 11)
for f in sorted(glob.glob("results/grid_combined_*.jsonl")):
    s = f.split("combined_")[1][:-6]; A, B = {K(r): r for r in ref(s) if r["mode"] == "main"}, {K(r): r for r in map(json.loads, open(f)) if r["mode"] == "main"}; I = sorted(set(A) & set(B), key=str)
    if not I: print(f"| {s} | 0 paired of {len(B)} | " + " | ".join(f"{c} {np.mean([cap(r, c) for r in B.values()]):.4f}" for c in ("mse_in", "mae_in", "mse_ex", "mae_ex")) + " |"); continue
    e = lambda c: f"{np.mean([cap(A[k], c) for k in I]):.4f} / {np.mean([cap(B[k], c) for k in I]):.4f}"
    print(f"| {s} | {len(I)} | {sum(rec(A[k]) for k in I)} / {sum(rec(B[k]) for k in I)} | {sum(rec(B[k]) and not rec(A[k]) for k in I)} | {sum(rec(A[k]) and not rec(B[k]) for k in I)} | " + " | ".join(e(c) for c in ("mse_in", "mae_in", "mse_ex", "mae_ex"))
          + f" | {sum(A[k]['status'] != 'ok' for k in I)} / {sum(B[k]['status'] != 'ok' for k in I)} | {np.median([A[k]['secs'] for k in I]):.0f} / {np.median([B[k]['secs'] for k in I]):.0f} |")
if glob.glob("results/grid_combined_real.jsonl"):  # the 28 real sets: speed (v2new), ridge and packages from origin/grid-mae, 120 s rows, same splits
    G = [json.loads(l) for l in subprocess.check_output(["git", "show", "origin/grid-mae:results/grid_mae_real.jsonl"], text=True).splitlines()]; T = {(r["method"], r["dataset"], r["split"]): r for r in G if r["budget"] == 120}; W = {"in": "in", "ex": "ex"}; sp = sorted({r["split"] for r in G}, key=lambda s: s[:2] == "ex")
    N = {r["case"]: r for r in map(json.loads, open("results/grid_combined_real.jsonl"))}; c1 = lambda x: 1. if x is None or not np.isfinite(x) else min(x, 1.); print(f"\n| real, {len(N)} sets | " + " | ".join(f"{m} {w}" for w in ("in", "ex") for m in ("MSE", "MAE", "share > 1.1 x ridge MSE")) + " |\n|---|" + "---|" * 6)
    val = {("combined", d, q): (c1(r.get("mse_" + w)), c1(r.get("mae_" + w))) if r["status"] == "ok" else (1., 1.) for d, r in N.items() for q, w in zip(sp, ("in", "ex"))} | {k: (c1(r["score_mse"]), c1(r["score"])) if r["status"] == "ok" else (1., 1.) for k, r in T.items()}
    for m in sorted({k[0] for k in val if all((k[0], d, q) in val for d in N for q in sp)}, key=lambda m: (m != "combined", m != "v2new", m)):  # methods with a row for every set
        print(f"| {m} | " + " | ".join(f"{np.mean([val[m, d, q][0] for d in N]):.3f} | {np.mean([val[m, d, q][1] for d in N]):.3f} | {np.mean([val[m, d, q][0] > 1.1 * val['ridge', d, q][0] for d in N]):.2f}" for q in sp) + " |")
    for d in N: print(d, *[f"{val['v2new', d, q][0]:.3f}->{val['combined', d, q][0]:.3f} (ridge {val['ridge', d, q][0]:.3f})" for q in sp], N[d]["key"][:60], sep=" | ")
