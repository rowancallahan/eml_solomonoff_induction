"""Near ties of the fresh test: python core_ties.py SEED ROWS.jsonl, run inside the frozen `root` checkout of step2_arms.sh. truth_scored is read before the truth is added to the list; in_near, n_near3 and rank after."""
import os, sys; [os.environ.setdefault(v,"1") for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")]
import json, numpy as np, core_poly as C, bench_unified as U
s=int(sys.argv[1]); D=C.data(s); row=next(json.loads(l) for l in open(sys.argv[2]) if f'"seed": {s},' in l)
g,r=U.fit(D["X"],D["y"],D["noise"],seed=s,budget=120*1.294,max_gb=3.5); m,st=r["m"],r["st"]; m.t_end=np.inf
sc=sorted([x.lp for x in m.cache.values() if np.isfinite(x.lp)],reverse=True); have=set(k for k,x in m.cache.items() if np.isfinite(x.lp))
u=C.truth(m,D["M"]); near=[x for x in m.finite() if x.lp>st.lp-3]; sd=D["ft"].std()/D["meta"]["snr"]; a,b=U.pred(st,D["Xt"]),U.pred(u,D["Xt"]); rms=lambda v:float(np.sqrt(np.mean(v**2)))
print(json.dumps(dict(seed=s,noise=D["noise"],rule=r["noise"],N=m.N,p=m.p,snr=D["meta"]["snr"],same_pick=U.key(st)==row["key"],pick=U.key(st),truth=U.key(u),gap=round(st.lp-u.lp,2),truth_scored=(u.top,u.trees) in have,in_near=any((x.top,x.trees)==(u.top,u.trees) for x in near),n_near3=len(near),rank=1+sum(l>u.lp+1e-9 for l in sc),
  d_rms=round(rms(a-b)/sd,4),d_max=round(float(np.abs(a-b).max()/sd),3),err_pick=round(rms(a-D["ft"])/sd,4),err_truth=round(rms(b-D["ft"])/sd,4),ex_pick=round(rms(U.pred(st,D["Xe"])-D["fe"])/sd,3),ex_truth=round(rms(U.pred(u,D["Xe"])-D["fe"])/sd,3)),default=lambda o:o.item()))
