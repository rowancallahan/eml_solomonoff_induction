"""N3finemapping stage-0 chains (informed moves only, as in G.run for p > 12): pool coverage and the first 20 sweeps from three starts. usage: python diagnose_chains.py > results/diag_chains.jsonl"""
import numpy as np, json
import graph_eml as G, data_papers as D, bench_unified as U
for k in (0, 1):
    X, y, b, meta = D.load(f"susie_trait{k}"); m = G.Model(X, y, "normal"); m.build(level=-1); path = m.greedy(80)
    leaves = {e[1] for e in m.pt if e[0] == "x"}; U.emit(dict(trait=k, pool_trees=len(m.pt), pool_entries=len(m.bE), leaves_in_pool=len(leaves), p=X.shape[1], T_pair_cap=m.T, path_len=len(path), path_best_K=len(max(path, key=lambda s: s.lp).trees), path_end_K=len(path[-1].trees)))
    for name, st0 in (("empty", m.state(0, [])), ("greedy_best", max(path, key=lambda s: s.lp)), ("greedy_end", path[-1])):
        ch = G.Chain(st0, 1., (0, 1, 0)); ch.mv = "informed"; kinds = dict(add=0, delete=0, swap=0, rejected=0, nostate=0); tr = []
        for sw in range(20):
            for _ in range(10):
                a = ch.st; m.informed(ch); b_ = ch.st
                if b_ is a: kinds["rejected"] += 1
                else: n0, n1 = len(a.trees), len(b_.trees); kinds["add" if n1 > n0 else "delete" if n1 < n0 else "swap"] += 1
            tr.append((len(ch.st.trees), round(ch.st.lp, 1)))
        U.emit(dict(trait=k, start=name, start_K=len(st0.trees), start_lp=round(st0.lp, 1), moves_in_20_sweeps=kinds, K_lp_every_4_sweeps=tr[3::4], final_K=len(ch.st.trees), final_lp=round(ch.st.lp, 1), truth_in_state=sorted(set(meta["causal"]) & {e[1] for e in ch.st.trees if e[0] == "x"})))
