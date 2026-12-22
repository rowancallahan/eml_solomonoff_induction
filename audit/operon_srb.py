"""Operon on SRBench at 120 s and 600 s (usage: operon_srb.py 120 | 600): SRBench's own check on OUR pick (operon_pick, MDL at the estimated noise), and whether any front member is right by the strict grade -> results/audit_operon_srb[600].jsonl"""
import sys, json, concurrent.futures as cf, audit_cells as A, operon_pick as OP, sympy as sp, srbench as S
def one(r):
    s = {0.: "srbench0", .01: "srbench1"}[r["noise"]]; X, y, Xc, fc = A.data(s, r["problem"], 0); F = r.get("front") or r["info"]["front"]; i = OP.pick(X, y, F)["mdl"]; d = OP.pick(X, y, F, sd=1.)["mdl"]; known = min(range(len(F)), key=lambda k: F[k]["mdl"]) if "mdl" in F[0] else None; D = S.load(r["problem"], r["noise"], 0); names = D[6]
    P_ = lambda k: sp.sympify(F[k]["expr"].replace("^", "**"), locals={f"X{j + 1}": v for j, v in enumerate(names)}); truth = sp.sympify(r["truth"], locals={str(v): v for v in names}); q = S.solved(truth, P_(i)); q1 = S.solved(truth, P_(d))
    G = [A.one("operon_x", s, r["problem"], 0, dict(expr=f["expr"].replace("^", "**"), exact=False), "front")["strict"] for f in F]
    return dict(suite=s, problem=r["problem"], solved=q[0], solved_runner=r["solved"], same=F[i]["expr"] == r["model"] if "front" in r else None, front_exact=any(G), pick_right=G[i], default=d, default_known=known, default_solved=q1[0], default_right=G[d], n_front=len(F))
if __name__ == "__main__":
    late = sys.argv[1] == "600"; R = [r for b, f in ([("srbench", f"srb_operon600_{x}") for x in ("n0", "n001", "n001b")] if late else [("grid-trig-operon", "grid_operon_srbench")]) for r in A.show(b, f)]; R = list({(r["problem"], r["noise"]): r for r in R}.values()); assert len(R) == 108
    with cf.ProcessPoolExecutor(4) as P, open(out := f"{A.ROOT}/results/audit_operon_srb{"600" * late}.jsonl.part", "w") as o:
        for q in P.map(one, R): print(json.dumps(q), file=o, flush=True)
    import os; assert sum(1 for _ in open(out)) == 108; os.replace(out, out.removesuffix(".part"))
