"""usage: python node_price_merge.py OUT.jsonl N ROWS.jsonl[:REDO.jsonl] ..   the reruns replace the old rows of their draws, both arms; asserts N complete pairs"""
import sys, json
out, n, src = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; D = {}
for s in src:
    a, *redo = s.split(":"); L = lambda f: [json.loads(l) for l in open(f)]; R, Q = L(a), L(redo[0]) if redo else []; q = {r["seed"] for r in Q}; assert q <= {r["seed"] for r in R}
    for r in [r for r in R if r["seed"] not in q] + [dict(r, redo=True) for r in Q]: k = (r["suite"], r["case"], r["seed"], r["arm"]); assert k not in D, k; D[k] = r
assert len(D) == 2 * n and all((*k[:3], a) in D for k in D for a in ("today", "nodes")), len(D); open(out, "w").writelines(json.dumps(r) + "\n" for r in D.values()); print(len(D), "rows,", sum(r.get("redo", False) for r in D.values()), "from reruns")
