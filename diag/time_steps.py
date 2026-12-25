"""Seconds each step runs past the deadline, as shares of the limit:  python diag/time_steps.py CODE_DIR n1800|sin200|fam SEED SECONDS   (fam: FAM = folder of grid-audit's family.py)"""
import os,sys,time,collections,json; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path[:0]=[sys.argv[1]]; import infer as I, model, bench_unified as U, numpy as np
b,s,B=sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); H=os.path.dirname(os.path.abspath(__file__))+"/../data_start/"
if b=="fam": sys.path.append(os.environ["FAM"]); import family as F; D=F.draw(s); X,y=D["X"],D["y"]
else: Z=np.load(H+b+".npz"); X,y=Z[f"{s}_X"],Z[f"{s}_y"]
M=[None]; out=collections.defaultdict(float); depth=[]
def wrap(c,n,lab):  # own seconds past the deadline, without those of steps inside it; first build of a model apart
    g=getattr(c,n)
    def f(*a,**k):
        m=next((x if hasattr(x,"t_end") else x.m for x in a if hasattr(x,"t_end") or hasattr(getattr(x,"m",None),"t_end")),M[0]); M[0]=m; l=lab+(" (first)" if n in("build","run") and "pt" not in m.__dict__ else ""); depth.append(0.); t=time.time(); r=g(*a,**k); e=time.time(); p=max(0,e-max(t,m.t_end)); inner=depth.pop(); out[l]+=p-inner
        if depth: depth[-1]+=p
        return r
    setattr(c,n,f)
for c,n in [(I,"run"),(I,"peel"),(I,"pick"),(I,"library"),*([(I,"dense")] if hasattr(I,"dense") else []),(I.Model,"build"),(I.Model,"adopt"),(I.Model,"finite"),(I.Model,"polish"),(I.Model,"icept"),(I.Model,"fit"),(I.Peel,"__init__"),(I.Peel,"waves"),(I.Peel,"best"),(I.Peel,"clean"),(I.Peel,"peel"),(I.Peel,"local"),(I.Peel,"exact")]+[(I.Model,k) for k in I.MOVES]: wrap(c,n,n if c is not I.Peel else "Peel."+n)
t=time.time(); U.fit(X,y,"normal",seed=s,max_gb=8,budget=B); d=time.time()-t; print(json.dumps(dict(code=sys.argv[1].split("/")[-1],block=b,seed=s,N=len(y),p=X.shape[1],limit=round(B,1),total=round(d/B,3),past={k:round(v/B,3) for k,v in sorted(out.items(),key=lambda z:-z[1]) if v/B>.003})),flush=True)
