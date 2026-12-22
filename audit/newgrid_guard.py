"""Limit guard (limit_guard.check) on the right answers of the new column (arm "ours", results/audit_newgrid.jsonl): side count, same choice of rows as for combined. usage: newgrid_guard.py TAG CODE, in the run directory of audit_cells"""
import sys, collections, multiprocessing, newgrid as N, limit_guard as G, leads as L
if __name__ == "__main__":
    W = {N.ident(r): r["eq"] for r in N.load(*sys.argv[1:3]) if r["status"] == "ok"}; R = [r | dict(raw=W[r["suite"], r["case"], r["seed"]] if len(r["expr"]) >= 300 else None) for r in L.J("audit_newgrid") if r["arm"] == "ours" and r["right"] and (r["suite"] == "linreg" or (r.get("move") or 0) >= .9)]
    with multiprocessing.Pool(4) as P: Q = P.map(G.check, R, chunksize=1)
    print(len(R), "looked at | only in a limit:", dict(collections.Counter(q["suite"] for q in Q if q["limit"])), "| not checkable:", dict(collections.Counter(q["suite"] for q in Q if q["limit"] is None)))
    for q in Q:
        if q["limit"]: print(f"  {q['err10']:.1e}", q["suite"], q["case"], q["seed"], q["expr"][:120])
