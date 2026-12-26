"""Second count of the real-data errors, separate from real_grade.py: Python's eval on numpy arrays, held-out y from the cleaned sets.  usage (in a checkout of real-data): recount.py DIR BLOCKDIR; c = the columns of a fold (constant ones are left out)"""
import sys,re,json,glob,numpy as np; from scipy.special import gamma; sys.path[:0]=["audit","."]; import real_sets as S, real_folds as F; G=sys.argv[1]; B=sys.argv[2]; C={}
D=json.load(open(G+"/names.json")); T={}; W=G+"/results/real_test/"; f=dict(sqrt=np.sqrt,log=np.log,ln=np.log,gamma=gamma,exp=np.exp,sin=np.sin,cos=np.cos,tan=np.tan,tanh=np.tanh,Abs=np.abs,abs=np.abs,cbrt=np.cbrt,square=np.square,cube=lambda q:q**3,inv=lambda q:1/q,pi=np.pi,E=np.e,asin=np.arcsin,sign=np.sign)
for q,n in D.items(): X,y,_=S.load(n); T[n]=(X,y,F.folds(n,len(y))); C|={int(k[:-2]):v for k,v in np.load(f"{B}/real_{int(q):02d}.npz").items() if k.endswith("_c")}
def ev(e,Z,t=np.float64): return np.broadcast_to(np.asarray(eval(re.sub(r"\b[xX](\d+)\b",lambda m:f"Z[:,{int(m[1])-1}]",re.sub(r"(?<![\w.])(\d+\.?\d*(?:[eE][-+]?\d+)?)(?![\w.])",r"c(\1)",re.sub(r"\b[xX](\d+)\b",r"x\1",e).replace("^","**")) if t==np.float32 else e.replace("^","**")),dict(f,Z=Z.astype(t),c=t))),len(Z))
def sets(P):  # {(set, fold): prediction or None}
    o={}
    for n,(X,y,k) in T.items():
        a=b=0
        for j in range(5):
            t=k==j; m=y[~t].mean(); p=P.get((n,j)); bad=p is None or not np.isfinite(p).all(); a+=((y[t]-(m if bad else p))**2).sum(); b+=((y[t]-m)**2).sum()
        o[n]=a/b
    return o
if __name__=="__main__":
    O=json.load(open(G+"/out.json")); base=O["base"]; g={}
    for r in O["rows"]: g.setdefault((r["arm"],base[str(r["seed"])]["name"]),[0,0]); v=g[r["arm"],base[str(r["seed"])]["name"]]; v[0]+=r["sq"] if r["ok"] else base[str(r["seed"])]["sq"]; v[1]+=base[str(r["seed"])]["sq"]
    P={}
    for l in open(G+"/arms.jsonl"):
        r=json.loads(l); n=D[str(r["seed"]//10)]; j=r["seed"]%10; X,y,k=T[n]
        if r["status"]=="ok" and r["secs"]<=135: P.setdefault(r["arm"],{})[n,j]=ev(r["expr"],X[k==j][:,C[r["seed"]]])
    for h in glob.glob(W+"*lin*_0.jsonl")+glob.glob(W+"*tab*_0.jsonl")+glob.glob(W+"*side*_0.jsonl"):
        N=np.load(h[:-6]+"_own.npz") if "side" not in h else None
        for l in open(h):
            r=json.loads(l); a=r.get("arm") or r["method"]; n=D[str(r["seed"]//10)]; j=r["seed"]%10; X,y,k=T[n]; Z=X[k==j][:,C[r["seed"]]]
            if r["status"]!="ok" or not a.startswith("tab") and r["secs"]>135: continue
            if a.startswith("tab"): p=N[f"{r['seed']}|{a}|out"]
            elif a.endswith("_x_own"): c,co,kind,i=(N[f"{r['seed']}|{a}|{q}"] for q in ("c","coef","kind","i")); p=float(c)+Z[:,i.astype(int)]@co
            elif a.endswith("_own"): continue
            else: p=ev(r["expr"],Z)
            P.setdefault(a,{})[n,j]=p
    for a in sorted(P):
        o=sets(P[a]); d={n:abs(min(1,o[n])-min(1,g[a,n][0]/g[a,n][1])) for n in o if (a,n) in g}; w=max(d,key=d.get); print(f"{a:18s} sets {len(d)} largest difference {d[w]:.1e} ({w})  mean {np.mean([min(1,o[n]) for n in d if n not in('auction_verification','degelder')]):.4f}")
