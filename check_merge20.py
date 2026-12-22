"""20 draws of the frozen test (host shard 2, answers of f258d6a that finished before the deadline): the merged code, same budget."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sys,json,time,numpy as np
import bench_synth as S, bench_unified as U, graph_eml as G, model as M
R=[r for r in map(json.loads,open("results/synth_frozen_2.jsonl")) if r["arm"]=="new" and r["status"]=="ok"]
P=[r for g in ("classic","rand","wide","nested") for r in [r for r in sorted(R,key=lambda r:r["seed"]) if r["group"]==g and r["secs"]<.8*.92*120*r["F"]][:5]]
if len(sys.argv)==1: print(*[r["seed"] for r in P]); sys.exit()
q=next(r for r in P if r["seed"]==int(sys.argv[1])); D=S.data(q["seed"]); g,d=U.fit(D["X"],D["y"],D["noise"],seed=q["seed"],budget=.92*120*q["F"],max_gb=3); st=d["st"]; m=d["m"]
raw=max(m.cache.values(),key=lambda s:s.lp); alone=M.Model(D["X"],D["y"],d["noise"]).score(st.top,st.trees).lp
print(json.dumps(dict(seed=q["seed"],group=q["group"],same_key=U.key(st)[:400]==q["key"],same_lp=abs(st.lp-q["lp"])<.006,same_noise=d["noise"]==q["rule_noise"],lp=[q["lp"],round(float(st.lp),2)],model_score=round(float(alone),2),raw_best_finite=bool(m.finite([raw])),old=q["key"][:80],new=U.key(st)[:80]),default=lambda o: o.item()),flush=True)
