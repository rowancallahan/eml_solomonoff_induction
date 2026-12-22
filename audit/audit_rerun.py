"""Check 7. Re-run a random sample through each runner's own code and compare with the stored rows.
usage: cd BRANCH_CHECKOUT; python audit_rerun.py KIND SUITE N OUT.jsonl      KIND: gplearn sindy autofeat sissopp bmsa bmsb bmsc pysrb v2like v2rand boom susier lasso"""
import sys, os, json, time, random, itertools, subprocess
sys.path.insert(0, os.getcwd()); kind, suite, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
L = lambda f: [json.loads(l) for l in open(f)]
F = dict(bmsa=f"grid_bms_{suite}", bmsb=f"grid_bms_{suite}", bmsc=f"grid_bms_{suite}", pysrb=f"grid_pysr_{suite}", v2like=f"grid_v2_{suite}", v2rand=f"grid_v2_{suite}").get(kind, f"grid_{kind}_{suite}")
R = L(f"results/{F}.jsonl"); S = random.Random(f"audit {kind} {suite}").sample(R, min(n, len(R)))
def last(cmd): p = subprocess.run([sys.executable, *cmd], capture_output=True, text=True); assert p.returncode == 0, p.stderr[-800:]; return json.loads(p.stdout.strip().splitlines()[-1])
def run(r):
    c, k = r["case"], r["seed"]
    if kind == "gplearn":
        import grid_run as G; i = next(j[2] for j in G.jobs(suite) if j[:2] == (c, k)); return last(["grid_run.py", "one", kind, suite, c, str(k), str(i)])
    if kind in ("sindy", "autofeat", "sissopp"): return last(["grid.py", "one", kind, suite, c, str(k)])
    if kind in ("bmsa", "bmsb"): return last(["grid_bms.py", "one", suite, c, str(k)])
    if kind in ("boom", "susier", "lasso"): return last(["lin_grid.py", "one", suite, c, str(k), r["method"]])
    if kind == "bmsc": import grid_bms as G; return last(["grid_bms.py", "one", suite, str([x[:2] for x in G.cases(suite)].index((c, k)))])
    if kind == "pysrb":
        import grid_pysr as G, rand_base as RB, numpy as np; _, _, rs, load = next(j for j in G.jobs(suite) if j[:2] == (c, k)); D = load(); t = time.time(); E = RB.pysr(D["X"], D["y"], rs); s = time.time() - t
        Q = [RB.score(e, D) for e in E]; ok = [bool(q[0] and q[2] <= RB.nroots(D)) for q in Q]; return dict(exact=ok[0], front_exact=any(ok), maxerr=Q[0][1], expr=str(E[0]), secs=s)
    if kind == "v2like":
        import new_forms as NF, bench_classic as BC; G = [(f"{n}|{l}", s) for n, l, s in itertools.product(NF.NEW, BC.LVL, (0, 1, 2))] if suite == "new_forms" else list(itertools.product(BC.T, (0, 1, 2)))
        d = last(["rand_like.py", suite, str(G.index((c, k)))]); return dict(exact=d["rule_strict"], expr=d["rule_key"], secs=d["secs"] + (d["rule_secs"] if d["rule_noise"] != d["fit_noise"] else 0))
    assert kind == "v2rand"; d = last(["bench_rand.py", c.split("_")[1], str(k), str(k + 1)]); return dict(exact=d["rule_strict"], expr=d["rule_key"], secs=d["rule_secs"])
if __name__ == "__main__":
    if kind == "v2rand": S = [r for r in S if r["status"] == "ok"]
    for r in S:
        t = time.time(); d = run(r); a, b = str(r["expr"])[:300], str(d["expr"])[:300]
        row = dict(kind=kind, suite=suite, case=r["case"], seed=r["seed"], stored=bool(r["exact"]), rerun=bool(d["exact"]), same_expr=a == b, secs=[r["secs"], round(d.get("secs") or time.time() - t, 1)], a=a[:90], b=b[:90])
        open(out, "a").write(json.dumps(row) + "\n"); print(kind, suite, r["case"], r["seed"], row["stored"], row["rerun"], row["same_expr"], row["secs"], flush=True)
