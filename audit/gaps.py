"""What is missing for a complete 120 s grid: columns with no rows, too few rows, or an old setup; and equations cut in storage.  python gaps.py"""
import json, os, collections
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = {(r["suite"], r["method"]): r for r in map(json.loads, open(f"{H}/results/audit_cells.jsonl"))}
S = "new_forms fair_term random nguyen odd autofe poisson wide classic linreg srbench0 srbench1".split(); M = "combined pysr pysr_pick operon bms sissopp sindy autofeat gplearn boom susier_Lp susier_pairs lasso".split(); left = collections.defaultdict(list); n = 0
for m in M:
    for s in S:
        r = C.get((s if s != "linreg" else "linreg_interaction", m)); t = r and r["n"] * (2 if s == "linreg" else 1); full = r and r["n_full"] * (2 if s == "linreg" else 1)
        w = "none" if not r else f"{t}/{full}" if t < full else f"{r['copied']} copied" if r.get("copied") else r["setup"] if r["setup"] != "final" else f"{r['nearly_unknown']} equations cut" if m in ("sindy", "autofeat", "gplearn", "lasso", "sissopp") and s != "linreg" and r["nearly_unknown"] else f"failed {r['failed']}/{r['n']}" if r["failed"] > r["n"] / 2 else ""
        if w: left[m, w].append(s); n += 1
print(f"{n} of {len(M) * len(S)} columns open"); [print(f"{m}: {', '.join(s)}: {w}") for (m, w), s in left.items()]
