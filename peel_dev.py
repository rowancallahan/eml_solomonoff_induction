"""Known search misses (development): does peel reach the truth's score? usage: SHARD=k/n python peel_dev.py [verbose cell/seed]"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, time, numpy as np, graph_eml as G, rand_diag as D
from bench_unified import key, shard, check
def rows():
    for f in ("rand_diag", "rand_like_diag", "search_additive_fair_term_diag", "new_forms_diag"):
        for l in open(f"results/{f}.jsonl"):
            r = json.loads(l)
            if r["cls"] == "search" and str(r.get("law"))[:3] not in ("N05", "N06", "N11", "N18", "N26"): yield {k: v for k, v in r.items() if v is not None}
def load(r): Z = D.L.cell(r["cell"], r["index"]) if "cell" in r else (lambda d: (d["X"], d["y"], d["Xt"], d["ft"]))((D.BR.sim_rand if r["suite"] == "rand_rand" else D.BR.rand_classic)(r["seed"])); return Z[:4]
if __name__ == "__main__":
    R = [r for r in shard(list(rows())) if len(sys.argv) < 2 or str(r.get("index", r.get("seed"))) in sys.argv[1:]]
    for r in R:
        if r["p"] > 12: continue
        X, y, Xt, ft = load(r); m = G.Model(X, y, r["rule_noise"]); top, T = D.parse(r["rule_key"]); m.Pf = X[:48]; mp = m.state(top, [(t, None) for t in T]); t = time.time()
        m.build(vs=(), level=-1); st, tab = G.peel(m, m.state(0, [])); dt = time.time() - t; gain = st.lp - mp.lp
        print(f"{'YES' if check(dict(st=st, m=m), Xt, ft, 1e-6)[0] else 'abv' if gain > r['d_lp'] else 'up ' if gain > .01 else 'no '} {r.get("cell") or r["suite"]} {r.get('index', r.get('seed'))} p{r['p']} N{r['N']} d {r['d_lp']} got {gain:.2f} {dt:.1f}s n{len(tab)} | {r['truth_key']} | {key(st)}", flush=True)
