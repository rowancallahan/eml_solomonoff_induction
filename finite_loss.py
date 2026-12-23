"""Why does a longer run end with a lower score (airfoil)? The best scored states of a fit, which of them pass the finiteness proof, and the smallest value of every argument that must not reach 0. usage: python finite_loss.py f0 normal SECONDS"""
import os, sys, time
import real_cv as C, infer as G, model as M, numpy as np
from scipy.stats import qmc; from scipy.optimize import minimize
np.seterr(all="ignore"); X,y,Z,z=C.split("ctr23_airfoil_self_noise",sys.argv[1]); keep=[]; P=G.peel
def peel(m,st,*a,**k): r=P(m,st,*a,**k); keep.append(r[1]); return r
G.peel=peel; m,tr=G.fast(X,y,sys.argv[2],budget=float(sys.argv[3])); T=sorted((s for q in keep for s in q.values() if np.isfinite(s.lp)),key=lambda s:-s.lp); lo,hi=X.min(0),X.max(0); t=time.time(); n=0; memo={}
def ok(s): return all(memo.setdefault((e,th),M.finite(e,lo,hi,th,2000)) if (e,th) not in memo else memo[e,th] for e,th in s.items())
print(sys.argv[1:],"peel states",len(T),"best %.1f"%T[0].lp)
for i,s in enumerate(T):
    if ok(s): print("best proven state of peel: rank",i+1,"lp %.1f"%s.lp,"checks %.1f s, %d trees"%(time.time()-t,len(memo))); break
    if time.time()-t>120: print("none proven in 120 s, reached rank",i+1); break
def risky(e,th):  # arguments that must not reach 0, with their constants
    out=[]
    def w(e,it):
        v=[next(it)] if M.free(e) else []; k=[w(c,it) for c in M.kids(e)]; th2=v+[c for q in k for c in q]
        if e[0] in("ln","sqrt","inv"): out.append((e[0],e[1],k[0]))
        if e[0]=="div": out.append(("div",e[2],k[1]))
        return th2
    w(e,iter(th)); return out
U=lo+(hi-lo)*qmc.Sobol(X.shape[1],seed=0).random_base2(14)
for e,th in T[0].items():
    if not M.finite(e,lo,hi,th,2000):
        for o,a,q in risky(e,th):
            if a[0]=="x": continue
            f=lambda V: M.ev(a,np.atleast_2d(V),iter(q)); v=f(U); sg=np.sign(np.median(v)); best=min(minimize(lambda u: float(sg*f(u)[0]),U[i],bounds=list(zip(lo,hi)),method="L-BFGS-B").fun for i in np.argsort(sg*v)[:15]); print("  ",o,M.show(a)[:110],"smallest value on the box %.4g, typical %.4g"%(best,abs(np.median(v))))
