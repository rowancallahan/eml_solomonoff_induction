"""Grades the development comparison on 870,000-870,119 in the order fixed in notes/new_law_test_plan.md.  usage, in the grid-linear checkout:
base BLOCK OUT ROWS.jsonl.. : a331ec8 ("ours") and PySR with both picks -> OUT_base.jsonl, OUT_amount.json (minimum amount for the error: max(.01, 10% of ours' gap to the leader)); to be committed
cand BLOCK OUT ROWS.jsonl.. : the candidate, only when OUT_amount.json is committed -> OUT_cand.jsonl and the four marks.  Size = nodes of the equation as in the audit; overlong = more than 3 times the truth's nodes; no equation counts as not overlong but as error 1."""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import json, subprocess, multiprocessing, numpy as np, sympy as sp, new_law_run as R, new_laws as NL, posterior as PO, truths as T
def one(a):
    arm, r, D = a; q = R.one(("ours" if arm == "cand" else arm, r, D)) | dict(arm=arm, host=r["host"], shard=r["shard"]); xs = sp.symbols(f"x1:{D['X'].shape[1] + 1}", positive=True); q["nodes_truth"] = T.nodes(NL.sym(D["truth"])); q["nodes"] = None if q["failed"] else T.nodes(R.parse(q["expr"], arm, xs)); q["overlong"] = q["nodes"] is not None and q["nodes"] > 3 * q["nodes_truth"]; return q
def rows(block, files, methods):
    B = {D["meta"]["seed"]: D for D in R.load(block)}; assert all(NL.digest(D) == D["sha256"] for D in B.values()); Q = {}
    for r in (json.loads(l) for f in files for l in open(f)): assert (k := (r["method"], r["seed"])) not in Q, k; Q[k] = r
    assert set(Q) == {(m, s) for m in ("ours", "cand", "pysr") for s in B}, "not complete: nothing is graded"; assert all(len({r["code"] for (m, _), r in Q.items() if m == n}) == 1 for n in ("ours", "cand", "pysr"))
    bad = {(r["host"], r["shard"]) for r in Q.values() if abs(r["host_factor_after"] / r["host_factor"] - 1) > .2}; assert not bad, ("drift", bad); assert all((Q["ours", s]["host"], Q["ours", s]["shard"]) == (Q["cand", s]["host"], Q["cand", s]["shard"]) for s in B), "not the same host"
    off = [(m, s) for (m, s), r in Q.items() if m in methods and r["status"] == "ok" and not R.reproduces(r | dict(method="ours" if m == "cand" else m), B[s])]; assert not off, ("printed equation is not the package's own prediction", off); return B, Q
def grade(J):
    with multiprocessing.Pool(4) as P: return P.map(one, J, chunksize=4)
def line(Q): return f"right {sum(q['right'] for q in Q)}, mse_in {np.mean([q['mse_in'] for q in Q]):.4f}, mse_ex {np.mean([q['mse_ex'] for q in Q]):.4f}, overlong {sum(q['overlong'] for q in Q)}, median s {np.median([q['secs'] for q in Q]):.1f}, failed {sum(q['failed'] for q in Q)}"
def base(block, out, files):
    B, Q = rows(block, files, ("ours", "pysr")); G = grade([(a, Q[a.split("_")[0], s], B[s]) for a in ("ours", "pysr", "pysr_pick") for s in B]); open(out + "_base.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in G)); E = {a: float(np.mean([q["mse_in"] for q in G if q["arm"] == a])) for a in ("ours", "pysr", "pysr_pick")}
    for a in E: print(a, line([q for q in G if q["arm"] == a]))
    A = PO.gap_amount(E["ours"], {a: v for a, v in E.items() if a != "ours"}); json.dump(dict(mse_in=E, amount_error=A, amount_rate=PO.AMOUNT["rate"]), open(out + "_amount.json", "w"), indent=1); print("minimum amount for the error", round(A, 5))
def cand(block, out, files):
    f = out + "_amount.json"; assert "TEST_ONLY" in os.environ or not subprocess.run(["git", "-C", os.path.dirname(f), "status", "--porcelain", f], capture_output=True, text=True, check=True).stdout and subprocess.run(["git", "-C", os.path.dirname(f), "ls-files", f], capture_output=True, text=True, check=True).stdout, "commit the amount first"; A = json.load(open(f)); O = {q["seed"]: q for q in map(json.loads, open(out + "_base.jsonl")) if q["arm"] == "ours"}
    B, Q = rows(block, files, ("cand",)); G = {q["seed"]: q for q in grade([("cand", Q["cand", s], B[s]) for s in B])}; open(out + "_cand.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in G.values())); print("ours", line(O.values())); print("cand", line(G.values())); K = sorted(O); assert K == sorted(G); d = [O[k]["mse_in"] - G[k]["mse_in"] for k in K]; a, b = [G[k]["right"] for k in K], [O[k]["right"] for k in K]
    print("only cand right", sum(x and not y for x, y in zip(a, b)), "| only ours right", sum(y and not x for x, y in zip(a, b))); print(f"| | {PO.HEAD} |\n|" + "---|" * 6); M = {}
    for n, kind, z, zs, m in (("right answers, points", "rate", PO.rate(a, b), PO.rate(a, b, tau=PO.TAU["rate"]), A["amount_rate"]), ("squared error in range", "error", PO.error(d), PO.error(d, tau=PO.TAU["error"]), A["amount_error"])): print(f"| {n}, sceptical (counts) | {PO.show(zs, kind, .8, m)} |\n| {n}, flat | {PO.show(z, kind, .8, m)} |"); M[n] = PO.summary(zs, kind, .8, m)["verdict"] == "ahead by the amount"
    n, o = (sum(q["overlong"] for q in v.values()) for v in (G, O)); t, u = (float(np.median([q["secs"] for q in v.values()])) for v in (G, O)); M |= {"overlong at most a third": n <= o / 3, "median time at most +10%": t <= 1.1 * u}; print("MARKS", M, "->", "PASSED" if all(M.values()) else "NOT PASSED"); return M
if __name__ == "__main__": c, block, out, *files = sys.argv[1:]; dict(base=base, cand=cand)[c](block, os.path.abspath(out), files)
