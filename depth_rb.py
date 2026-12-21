"""Time-to-MAP and recovery against tree depth (graph-v2 headline, unchanged code), rand-bench DEV draws.
usage: SHARD=k/n python depth_rb.py rand|classic A B > results/depth_GEN.jsonl.   Depth = max root depth of the MAP (operation nodes on the longest path, + 1 for an exp top).
time_to_map = when the final MAP structure (best lp before polish) was first scored, from the start of the fit."""
import sys, time, numpy as np, graph_eml as G, bench_unified as U, bench_rand as BR
STATE0, T = G.Model.state, {}
def state(s, top, items):  # record the first-scoring time of every structure
    st = STATE0(s, top, items); T.setdefault(id(st), time.time()); return st
G.Model.state = state
def depth(e): return 0 if e[0] in ("x", "1") else 1 + max([depth(c) for c in G.kids(e)] or [0])

def run(gen, a, b):
    for seed in U.shard(range(int(a), int(b))):
        D = (BR.sim_rand if gen == "rand" else BR.rand_classic)(seed); noise = BR.FIT[D["meta"]["noise_family"]]; T.clear(); t0 = time.time()
        r = U.fit1(D["X"], D["y"], noise, seed=seed); m = r["m"]; best = max(m.cache.values(), key=lambda s: s.lp); st = r["st"]; ok, info = U.check(r, D["Xt"], D["ft"], 1e-6)
        U.emit(dict(D["meta"], suite="depth_" + gen, truth=D["truth"], key=U.key(st), depth=max([depth(e) for e in st.trees] or [0]) + st.top, K=len(st.trees),
                    strict=bool(ok and (D["meta"]["fam"] == "law" or len(st.trees) <= len(D["terms"]))), numeric=bool(info and info["maxerr"] < .01),
                    time_to_map=T[id(best)] - t0, secs=r["secs"], expanded=r["expanded"], n_scored=r["n_scored"]))

if __name__ == "__main__": run(*sys.argv[1:4])
