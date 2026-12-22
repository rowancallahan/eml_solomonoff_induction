"""Noise rule on fair_term: runs where lognormal was chosen on normal noise. Truth scored under both families; MAPs from the stored rows."""
import sys, json, numpy as np; sys.path.insert(0, ".")
import graph_eml as G, rand_diag as RD, rand_like as L, bench_unified as U
R = [json.loads(l) for l in open("results/rand_like.jsonl")]; R = [r for r in R if r["cell"] == "fair_term"]; print("lognormal chosen:", sum(r["rule_noise"] == "lognormal" for r in R), "of", len(R), "| y > 0 runs:", sum(L.cell("fair_term", r["index"])[1].min() > 0 for r in R))
for r in R:
    if r["rule_noise"] != "lognormal": continue
    X, y, Xt, ft, _, me, _ = L.cell("fair_term", r["index"]); o = {}
    for nz in ("normal", "lognormal"):
        m = G.Model(X, y, nz); m.Pf = X[:48]; best = -np.inf
        for t, T in RD.truths(me["terms"], "law"):
            st = m.polish(m.state(t, [(e, None) for e in sorted(map(G.canon, T), key=repr)])); best = max(best, st.lp)
        k = r["key"] if nz == "normal" else r["rule_key"]; top, T = RD.parse(k); mp = m.state(top, [(e, None) for e in T]); o[nz] = (round(mp.lp, 1), round(best, 1))
    print(f"{r['law'][:28]:28s} s{r['seed']} strictN={r['strict']} | normal MAP {o['normal'][0]} truth {o['normal'][1]} | lognormal MAP {o['lognormal'][0]} truth {o['lognormal'][1]} | MAP_N: {r['key'][:40]} | MAP_L: {r['rule_key'][:40]}")
