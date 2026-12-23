"""Why does a longer run end with a lower score (airfoil)? The best scored states of a fit, which of them pass the finiteness proof, and the smallest value of every argument that must not reach 0. The box is searched at its corners and edges first: inner points alone miss poles that sit there. usage: python finite_loss.py f0 normal SECONDS"""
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
import itertools
p=X.shape[1]; assert p<=12; CO=np.array(list(itertools.product(*zip(lo,hi)))); ED=[]  # all corners; every edge at 2,001 points; then inner points, and descents from the lowest points of each kind
for c in itertools.product((0,1),repeat=p-1):
    for j in range(p): V=np.insert(np.where(c,np.delete(hi,j),np.delete(lo,j)),j,0.); W=np.tile(V,(2001,1)); W[:,j]=np.linspace(lo[j],hi[j],2001); ED.append(W)
ED=np.concatenate(ED); IN=lo+(hi-lo)*qmc.Sobol(p,seed=0).random_base2(16)
for r,s in enumerate(T[:3],1):
    for e,th in s.items():
        if M.finite(e,lo,hi,th,2000): continue
        print("state",r,"%.1f"%s.lp,"not proven:",M.show(e)[:150]); print("   non-finite values of the term: corners",int((~np.isfinite(M.ev(e,CO,iter(th)))).sum()),"of",len(CO),"| edge points",int((~np.isfinite(M.ev(e,ED,iter(th)))).sum()),"| inner points",int((~np.isfinite(M.ev(e,IN,iter(th)))).sum()))
        for o,a,q in risky(e,th):
            if a[0]=="x": continue
            f=lambda V: M.ev(a,np.atleast_2d(V),iter(q)); sg=np.sign(np.median(f(IN))); low=[]
            for U in (CO,ED,IN):
                v=sg*f(U); v=np.where(np.isfinite(v),v,-np.inf); i=np.argsort(v)[:15]; low+=[v[i[0]]]+[float(minimize(lambda u: float(sg*f(u)[0]),U[k],bounds=list(zip(lo,hi)),method="L-BFGS-B").fun) for k in i if np.isfinite(v[k])]
                if not np.isfinite(v[i[0]]): break
            print("     ",o,M.show(a)[:100],"smallest: corners %.4g, all %.4g; sign change (pole or log of <= 0):"%(low[0],np.nanmin(low)),bool(np.nanmin(low)<=0))
