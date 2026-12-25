"""Trial check of family_side.py, status only: AUD=<checkout of grid-audit> python family_side_check.py BLOCK.npz ROWS.jsonl   Can the grader read every equation (all picks), and does it give the package's own training error (1%)?  Prints no equation and no error."""
import os, sys, json, collections, numpy as np, sympy as sp; sys.path[:0] = [os.environ["AUD"] + "/audit", os.environ["AUD"]]; import new_law_run as R, family_grade as FG; Z = np.load(sys.argv[1]); Q = [json.loads(l) for l in open(sys.argv[2])]; bad = []
for r in Q:
    if r["status"] != "ok": continue
    X, y = Z[f"{r['seed']}_X"], Z[f"{r['seed']}_y"]; xs = FG.syms(X.shape[1])
    for k, (e, m) in enumerate([(r["expr"], r["mse_train"])] + [(q["expr"], q["mse"]) for q in r.get("front", [])]):
        e = R.parse(e, "", xs); assert e.free_symbols <= set(xs)
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*X.T)), len(y)); q = float(np.mean((v - y) ** 2))
        if not (np.isrealobj(v) and abs(q / m - 1) < .01): bad.append((r["seed"], r["method"], k, "ratio %.3g" % (q / m)))
for m in dict.fromkeys(r["method"] for r in Q): P = [r for r in Q if r["method"] == m]; ok = [r for r in P if r["status"] == "ok"]; print(m, len(P), "fits", dict(collections.Counter(r["status"] for r in P)), "| late over 125 s:", sum(r["secs"] > 125 for r in ok), "| longest", max([r["secs"] for r in ok], default=None), "| GB at most", max(r["peak_gb"] for r in P), "| setting used", dict(collections.Counter(r.get("rung") for r in ok)), "| not ok:", [(r["seed"], r["status"], r["secs"], (r.get("error") or "").strip().splitlines()[-1:]) for r in P if r["status"] != "ok"])
print("host factor", Q[0]["host_factor"], Q[0]["host_factor_after"], "| equations that do not give the package's own error:", bad)
