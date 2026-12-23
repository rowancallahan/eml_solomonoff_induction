"""Final block of w = 1/2 (mild-symbolic 8301b4e0): regrades all 400 equations with family_grade.py and recomputes the marks.  usage, in the grid-linear checkout, PYTHONPATH = this directory: w_regrade.py ROWS.jsonl .. (the three raw files)"""
import sys, json, multiprocessing, numpy as np, hashlib; A=sys.argv[1:]; sys.argv=["x"]
import family_grade as G, posterior as PO
R=[json.loads(l)|dict(status="ok") for f in A for l in open(f)]; print("rows",len(R),{(r["arm"],tuple(r["theta"]),r["host"]):sum(q["arm"]==r["arm"] and q["host"]==r["host"] for q in R) for r in R}, "block",{r["block"] for r in R})
assert sorted((r["seed"],r["arm"]) for r in R)==sorted((s,a) for s in range(810300,810500) for a in ("now","half"))
with multiprocessing.Pool(4) as P: Q=P.map(G.one,[{k:r[k] for k in ("seed","arm","secs","status","expr")}|dict(secs=min(r["secs"],1)) for r in R],chunksize=4)
bad=[(r["seed"],r["arm"],k,r[k],q[k]) for r,q in zip(R,Q) for k in ("right","variables","strict","found","detectable","false","false_sym","mild","mild_found","mse_in","mse_ex","cell") if (abs(r[k]-q[k])>1e-6 if isinstance(r[k],float) else r[k]!=q[k])]; print("differences",len(bad),bad[:8])
V={a:{q["seed"]:q|dict(secs=r["secs"]) for q,r in zip(Q,R) if q["arm"]==a} for a in ("now","half")}; K=range(810300,810500); v=lambda a,k:np.array([float(V[a][s][k]) for s in K]); L=np.array([V["now"][s]["cell"]=="L" for s in K])
print("secs over 125:",[(s,a,V[a][s]["secs"]) for a in V for s in K if V[a][s]["secs"]>125], "max", {a:v(a,"secs").max() for a in V}, "failed",sum(q["failed"] for q in Q))
def marks(d,tag):
    e=PO.error(d,tau=PO.TAU["error"]); r=PO.rate((v("half","right")>0).tolist(),(v("now","right")>0).tolist(),tau=PO.TAU["rate"]); E,S=PO.summary(e,"error",.8,.01),PO.summary(r,"rate",.8,.03)
    print(tag,"error median %.4f 80%% [%.4f, %.4f]"%(E["median"],E["lo"],E["hi"]),"| right %.2f [%.2f, %.2f]"%tuple(100*S[k] for k in ("median","lo","hi")),"| rule B",(E["lo"]>0 and E["median"]>=.01) or (S["lo"]>0 and S["median"]>=.03),"| flat error", "%.4f [%.4f, %.4f]"%tuple(np.percentile(PO.error(d),[50,10,90])))
d=v("now","mse_in")-v("half","mse_in"); marks(d,"all"); o=np.argsort(-d); print("largest gains",[(int(K[i]),round(d[i],3)) for i in o[:5]],"losses",[(int(K[i]),round(d[i],3)) for i in o[-4:]])
for n in (1,2,3): x=np.delete(d,o[:n]); print("without the",n,"largest gains: mean",round(x.mean(),4),"PO median %.4f 80%% [%.4f, %.4f]"%tuple(np.percentile(PO.error(x,tau=PO.TAU["error"]),[50,10,90])))
for a in V: print(a,"right",v(a,"right").sum(),"mse",round(v(a,"mse_in").mean(),4),"hidden",v(a,"mild_found").sum(),"of",v(a,"mild").sum(),"false_sym per L",v(a,"false_sym")[L].mean(),"median s",np.median(v(a,"secs")))
print("L sets",L.sum(),"gained/lost",((v("half","right")>0)&~(v("now","right")>0)).sum(),((v("now","right")>0)&~(v("half","right")>0)).sum())
