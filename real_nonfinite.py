"""Rows with a prediction that is not finite (new and old version) or beyond the training range of y by more than one range R (new): are they inside the training box? usage: python real_nonfinite.py"""
import json,glob,csv,sys,os,numpy as np
sys.path.insert(0,os.getcwd()); sys.argv=["x","report"]; import real_next as N
C=N.C; np.seterr(all="ignore")
def box(n,s,label,bad=None):
    import importlib; os.environ.pop("MORE",None); os.environ|=dict(MORE="1") if n in N.MORE else {}; importlib.reload(N.D)
    X,y,Z,z=C.split(n,s); lo,hi=X.min(0),X.max(0); out=np.maximum(lo-Z,Z-hi)/np.where(hi>lo,hi-lo,1); 
    print(label,n,s,"train",X.shape,"test",Z.shape,"finite data",np.isfinite(X).all(),np.isfinite(Z).all(),"test rows outside box",(out>0).any(1).sum())
    for j in range(X.shape[1]): print("   x%d"%j,"train",lo[j],hi[j],"test",Z[:,j].min(),Z[:,j].max(),"n unique",len(np.unique(X[:,j])),"zeros train/test",(X[:,j]==0).sum(),(Z[:,j]==0).sum())
    if bad is not None:
        for i in bad: print("   BAD row",i,"y",z[i],"outside:",{f"x{j}":(float(Z[i,j]),float(lo[j]),float(hi[j]),round(float(out[i,j]),3)) for j in np.where(out[i]>0)[0]} or "INSIDE BOX", "x",Z[i].tolist())
def evalold(r):
    import importlib; n=r["set"]; os.environ.pop("MORE",None); os.environ|=dict(MORE="1") if n in N.MORE else {}; importlib.reload(N.D); X,y,Z,z=C.split(n,"f"+r["fold"]); g=dict(exp=np.exp,ln=np.log,log=np.log,sqrt=np.sqrt,sin=np.sin,cos=np.cos,inv=np.reciprocal)
    q=lambda A: np.broadcast_to(eval(r["equation"].replace("^","**"),g|{f"x{j+1}":A[:,j] for j in range(A.shape[1])}),len(A)); p=q(Z); b=np.where(~np.isfinite(p))[0]; print("bad",len(b),p[b],"train finite",np.isfinite(q(X)).all()); box(n,"f"+r["fold"],"OLD",b)
for f in glob.glob("results/real_next/*.jsonl"):
    for r in map(json.loads,open(f)):
        p=np.array(r["out"]["equation"]["pred"],float)
        if not np.isfinite(p).all():
            o=r["out"]["equation"]; print({k:o[k] for k in o if k!="pred"}); b=np.where(~np.isfinite(p))[0]; print("bad",len(b),"of",len(p),p[b][:10],"largest finite",np.nanmax(np.abs(p[np.isfinite(p)]))); box(r["dataset"],r["split"],"NEW",b)
for r in csv.DictReader(open("results/real_runs.csv")):
    if r["method"]=="ours" and r["status"]=="not finite": print("OLD",r["set"],r["fold"],r["noise"],r["equation"]); evalold(r)
import re; print("== new fits: predictions beyond the training range of y by more than 1 R / 3 R, distance over the inputs used")
import importlib; c=[0,0,0,0]
for f in glob.glob("results/real_next/*.jsonl"):
    for r in map(json.loads,open(f)):
        n,s=r["dataset"],r["split"]; os.environ.pop("MORE",None); os.environ|=dict(MORE="1") if n in N.MORE else {}; importlib.reload(N.D); X,y,Z,z=C.split(n,s); o=r["out"]["equation"]; p=np.array(o["pred"],float); assert len(p)==len(Z); R=np.ptp(y); far=np.where(np.isfinite(p),np.maximum(y.min()-p,p-y.max())/R,np.inf); u=sorted({int(k)-1 for k in re.findall(r"x(\d+)",o["key"])}); lo,hi=X.min(0),X.max(0); ex=(np.maximum(lo-Z,Z-hi)[:,u]).max(1) if u else np.zeros(len(Z)); c[0]+=len(p); c[1]+=(ex>0).sum(); c[2]+=(far>1).sum(); c[3]+=((far>1)&(ex<=0)).sum()
        for i in np.where(far>1)[0]: print(n,s,"row",i,"far",round(float(far[i]),2),"INSIDE" if ex[i]<=0 else "outside",{f"x{j+1}":(float(Z[i,j]),float(lo[j]),float(hi[j])) for j in u if not lo[j]<=Z[i,j]<=hi[j]},o["key"][:200])
print("rows, outside box in a used input, beyond 1 R, of these inside:",c)
