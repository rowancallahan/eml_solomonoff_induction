"""usage: python real_export.py WORKTREE_OF_GRID_MAE : this host's PySR / BMS rows of real_grid.py -> results/real_{pysr,bms}600.jsonl (front also as expr / loss / complexity, best = the default pick)"""
import sys, json
R = [json.loads(l) for l in open(f"{sys.argv[1]}/results/real_runs.jsonl")]
for m in ("pysr", "bms"):
    rows = [r for r in R if r["method"] == m and r["budget"] == 600]; assert len({r["dataset"] for r in rows}) == len(rows)
    for r in rows:
        if "front" in r: r["front"] = [dict(f, loss=f["mse"], complexity=f["length"]) for f in r["front"]]; r["best"] = r["equation"]
    open(f"results/real_{m}600.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(m, len(rows), {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}})
