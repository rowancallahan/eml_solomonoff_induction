"""Operon on SRBench at 120 s and 600 s (usage: operon_srb.py 120 | 600): SRBench's own check on OUR pick (operon_pick, MDL at the estimated noise), and whether any front member is right by the strict grade -> results/audit_operon_srb[600].jsonl"""
import sys, json, concurrent.futures as cf, audit_cells as A, operon_pick as OP, sympy as sp, srbench as S
def one(r):
    s = {0.: "srbench0", .01: "srbench1"}[r["noise"]]; X, y, Xc, fc = A.data(s, r["problem"], 0); F = r.get("front") or r["info"]["front"]; i = OP.pick(X, y, F)["mdl"]; D = S.load(r["problem"], r["noise"], 0); names = D[6]
    m = sp.sympify(F[i]["expr"].replace("^", "**"), locals={f"X{j + 1}": v for j, v in enumerate(names)}); truth = sp.sympify(r["truth"], locals={str(v): v for v in names}); q = S.solved(truth, m)
    G = [A.one("operon_x", s, r["problem"], 0, dict(expr=f["expr"].replace("^", "**"), exact=False), "front")["strict"] for f in F]
    return dict(suite=s, problem=r["problem"], solved=q[0], solved_runner=r["solved"], same=F[i]["expr"] == r["model"] if "front" in r else None, front_exact=any(G), pick_right=G[i], n_front=len(F))
if __name__ == "__main__":
    late = sys.argv[1] == "600"; R = [r for b, f in ([("srbench", "srb_operon600_n001"), ("srbench", "srb_operon600_n001b")] if late else [("grid-trig-operon", "grid_operon_srbench")]) for r in A.show(b, f)]; R = list({(r["problem"], r["noise"]): r for r in R}.values()); assert len(R) == (54 if late else 108)
    with cf.ProcessPoolExecutor(4) as P, open(f"{A.ROOT}/results/audit_operon_srb{"600" * late}.jsonl", "w") as o:
        for q in P.map(one, R): print(json.dumps(q), file=o, flush=True)
