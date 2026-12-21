# Hand-check plot: same cell numbers as figures/unified_recovery.png, plain matplotlib. Input: figures/unified_recovery_cells.jsonl (written by make_report.py).
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open("figures/unified_recovery_cells.jsonl")]
rows = sorted({(r["suite"], r["case"]) for r in R}); ms = sorted({r["method"] for r in R})
H = np.full((len(rows), len(ms)), np.nan)
for r in R: H[rows.index((r["suite"], r["case"])), ms.index(r["method"])] = r["rec"] / r["n"]
plt.figure(figsize=(8, 20)); plt.imshow(H, aspect="auto"); plt.xticks(range(len(ms)), ms, rotation=90)
plt.yticks(range(len(rows)), [f"{s}/{c}" for s, c in rows], fontsize=5); plt.colorbar(); plt.savefig("figures/unified_recovery_ugly.png", dpi=80)
