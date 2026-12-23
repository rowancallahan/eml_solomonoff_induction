"""Is the fast ranking of near.py enough?  Rehearsal laws (SEMI_BASE=0), short fits: the note against the same note with the exact score of EVERY candidate; every reported score against model.score's own value.  usage: near_check.py LAW"""
import os,sys; sys.argv=[sys.argv[0],"none",*sys.argv[1:]]
import near_run as R, numpy as np, time, json; np.seterr(all="ignore")
import semi_real as F; l=int(sys.argv[2]); D=F.draw(4*l); [sys.modules.pop(k,None) for k in ("model","infer","bench_unified","graph_eml","bench_suites","icept")]; sys.path[:0]=[R.WT+"/comb",os.path.dirname(R.ME)]
import infer, bench_unified as U, near
r=U.fit(D["X"],D["y"],"normal",budget=40)[1]; m,st=r["m"],r["st"]
def run(show,slack): near.SHOW,near.SLACK=show,slack; t=time.time(); N=near.note(m,st); return {(e,a[1]):a[3] for e,_,A in N for a in A},time.time()-t,N
a,ta,N=run(3,(.5,2)); b,tb,_=run(10**6,(1e9,0)); top={}
for (e,f),d in sorted(b.items(),key=lambda z:z[1]): top.setdefault(e,[]).append((f,d))
want={(e,f):d for e,v in top.items() for f,d in v[:3]}; miss={k:round(d,2) for k,d in want.items() if k not in a and not any(abs(d-x)<1e-6 for (e,_),x in a.items() if e==k[0])}
print(l,F.TABLES[l%len(F.TABLES)],"K",len(st.trees),"note",len(a),"brute",len(want),"missed",miss,"secs %.2f %.2f"%(ta,tb),near.text(N)[:-1],flush=True)
