"""nguyen counts an answer as right at < 1% error (the suite's own rule); here the structure is checked as in every other suite: refit to the noiseless f to 1e-6, no zero roots. usage: python shape_strict.py ROWS.jsonl -> adds 'strict'"""
import sys, json, shape_bench as SB, rand_diag as RD, graph_eml as G, bench_unified as U
R = [json.loads(l) for l in open(sys.argv[1])]
for r in R:
    r["strict"] = r["right"]
    if r["suite"] != "nguyen" or not r["right"]: continue
    X, y, nz, Xt, ft, *_ = SB.data(r["suite"], r["case"], r["seed"]); m = G.Model(X, y, r["noise"]); m.Pf = X[:48]; top, T = RD.parse(r["key"]); st = m.state(top, [(t, None) for t in T]); r["strict"] = bool(U.check(dict(st=st, m=m), Xt, ft, 1e-6)[0]) or any(e < 1e-6 and not z for e, _, z in [RD.exact(G.Model(Xt, ft), top, tuple(st.trees))]) if ft.min() > 0 or not top else False
open(sys.argv[1], "w").write("".join(json.dumps(r) + "\n" for r in R)); V = {}
[V.setdefault((r["suite"], r["case"], r["seed"]), {}).__setitem__(r["arm"], r) for r in R]
for n, S in (("all", V), ("nguyen", {k: v for k, v in V.items() if k[0] == "nguyen"})): print(n, len(S), "strict right:", {a: sum(v[a]["strict"] for v in S.values()) for a in ("A", "L", "B", "Ag", "Bg")}, "| against A gained / lost:", {a: (sum(v[a]["strict"] > v["A"]["strict"] for v in S.values()), sum(v[a]["strict"] < v["A"]["strict"] for v in S.values())) for a in ("Ag", "Bg")})
for k, v in V.items():
    if k[0] == "nguyen": print(k[1:], {a: (v[a]["right"], v[a]["strict"], v[a]["key"][:45]) for a in ("A", "Bg")})
