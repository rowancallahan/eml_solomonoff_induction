"""Errors of the new column (grid_mae.jsonl, branch grid-mae) against combined and every rival: leads.error, same caps and time limit as for combined.  usage: newgrid_errors.py METHOD -> audit/newgrid_errors.txt, results/audit_newgrid_errors.jsonl"""
import sys, json, collections, leads as L
RIVALS = ("combined", "pysr", "pysr_pick", "operon", "operon_default", "bms", "sissopp"); N = dict(classic=240, wide=108, autofe=21, odd=16, poisson=48, nguyen=36, new_forms=210, fair_term=120, random=102, linreg=60, srbench0=54, srbench1=54)
M = collections.defaultdict(dict)
for r in L.G("origin/grid-mae:results/grid_mae.jsonl"): assert (r["case"], r["seed"]) not in M[r["suite"], r["method"]] or r["method"] not in (*RIVALS, sys.argv[1]), r; M[r["suite"], r["method"]][r["case"], r["seed"]] = r
def E(r, c, ours): return None if r["status"] == "cut" else 1. if ours and (r["secs"] or 0) > 121 or r["mse_" + c] is None else min(1., r["mse_" + c])
if __name__ == "__main__":
    out = []
    for s, n in N.items():
        A = M[s, sys.argv[1]]; assert len(A) == n, (s, len(A))
        for b in RIVALS:
            if len(Q := M[s, b]) != n: print("not complete:", s, b, len(Q)); continue
            assert set(A) == set(Q), (s, b); out += [dict(suite=s, measure="mse_" + c, method=sys.argv[1], rival=b, **L.error({k: E(r, c, True) for k, r in A.items()}, {k: E(r, c, b == "combined") for k, r in Q.items()}, s)) for c in ("in", "ex")]
    V = {(r["suite"], r["measure"], r["rival"]): r["verdict"] for r in out}
    for r in out:
        if r["rival"] == "operon" and r["verdict"] == "ahead" and V[r["suite"], r["measure"], "operon_default"] != "ahead": r["verdict"] = "level"
    open(f"{L.H}/results/audit_newgrid_errors.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out)); D = {(r["suite"], r["measure"], r["rival"]): r for r in out}
    with open(f"{L.H}/audit/newgrid_errors.txt", "w") as o:
        print("| suite | range | " + " | ".join(RIVALS) + " |\n|" + "---|" * (2 + len(RIVALS)), file=o)
        for s in N:
            for c in ("in", "ex"): print(f"| {s} | {c} | " + " | ".join(f"{r['diff']:+.2g} [{r['lo']:+.2g}, {r['hi']:+.2g}] {r['verdict']}" if (r := D.get((s, "mse_" + c, b))) else "-" for b in RIVALS) + " |", file=o)
