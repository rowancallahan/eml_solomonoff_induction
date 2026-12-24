"""Which steps run past the deadline:  CODE=folder python diag/time_overrun.py SEED SECONDS (open laws of data_start/n1800)"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"; sys.path.insert(0,os.path.abspath(os.environ["CODE"])); import infer as I, model, bench_unified as U, numpy as np
Z=np.load(os.path.dirname(os.path.abspath(__file__))+"/../data_start/n1800.npz"); s=sys.argv[1]; M=[None]
def wrap(c,n):
    g=getattr(c,n)
    def f(*a,**k):
        t=time.time(); r=g(*a,**k); d=time.time()-t; m=next((x for x in a if hasattr(x,"t_end")),M[0]); M[0]=m
        if d>1 and time.time()>m.t_end-1: print(f"  {n}: {d:.1f} s, ended {time.time()-m.t_end:+.1f} s after the deadline",flush=True)
        return r
    setattr(c,n,f)
wrap(I,"run"); wrap(I,"peel")
for n in [n for n in I.Model.__dict__ if callable(I.Model.__dict__[n]) and not n.startswith("__")]: wrap(I.Model,n)
t=time.time(); U.fit(Z[s+"_X"],Z[s+"_y"],"normal",seed=int(s),max_gb=8,budget=float(sys.argv[2])); print(s,"total",round(time.time()-t,1),"limit",sys.argv[2])
