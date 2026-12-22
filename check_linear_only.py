"""Checks of linear_only=True (run where linear_only.patch is applied): prior sums to 1, MAP = enumeration of all subsets (p <= 9), fast scores = exact for every move, evidence of the all-inputs state = direct Gaussian computation."""
import sys,itertools; import numpy as np, infer as G
from scipy.special import logsumexp; rng=np.random.default_rng(0); INF=np.inf
for N,p in ((40,1),(40,2),(50,5),(60,9),(10,9),(40,14),(30,45)):
    X=rng.normal(size=(N,p)); X[:,0]*=3; y=5+X[:,0]-(X[:,3] if p>3 else 0)+rng.normal(size=N)*.7; m,tr=G.fast(X,y,linear_only=True); b=max(m.finite(),key=lambda q:q.lp); assert abs(np.exp(m.size(np.arange(p+1))+[float(G.gammaln(p+1)-G.gammaln(k+1)-G.gammaln(p-k+1)) for k in range(p+1)]).sum()-1)<1e-9
    if p<=9:   # all subsets
        A={S:m.score(0,tuple(("x",j) for j in S)) for k in range(p+1) for S in itertools.combinations(range(p),k)}; B=max(A.values(),key=lambda q:q.lp); assert abs(B.lp-b.lp)<1e-9,(N,p,B.trees,b.trees)
    n=0
    for S in ([],[0],[1,2],[0,3,4,6]):   # fast = exact for every move
        if max(S+[0])>=p or len(S)>=p: continue
        st=m.state(0,[(("x",j),()) for j in S]); nb,cur,_,kp=m.nbr(st,1.); nT=len(m.pt); it=st.items()
        for i in np.flatnonzero(np.isfinite(nb)):
            out=None if i<nT else kp[i-nT] if i<nT+len(kp) else kp[(i-nT-len(kp))//nT]; j=i if i<nT else None if i<nT+len(kp) else (i-nT-len(kp))%nT; e=m.state(0,[z for k,z in enumerate(it) if k!=out]+([] if j is None else [(m.pt[j],())])); assert abs(nb[i]-cur-e.lp+st.lp)<1e-6,(S,i,nb[i]-cur,e.lp-st.lp); n+=1
    # every-input state against the integral by brute force: y ~ N(a, s2 (I + lam ZZ'))
    Z=(X-X.mean(0))/X.std(0); lam=np.minimum(np.array([.1,.3,1,3,10,30])*(N-1)/(Z*Z).sum(),1); H=np.linalg.qr(np.c_[np.ones(N),rng.normal(size=(N,N-1))])[0][:,1:]; u=H.T@y; L=[]
    for l in lam: C=np.eye(N-1)+l*H.T@Z@Z.T@H; L.append(-np.linalg.slogdet(C)[1]/2-(N-1)/2*np.log(u@np.linalg.solve(C,u)/(u@u)))
    f=m.cache[0,tuple(sorted((("x",j) for j in range(p)),key=repr))]; assert abs(f.lev-(m.c0+logsumexp(L)-np.log(6)))<1e-6; print("N",N,"p",p,"answer",[e[1]+1 for e in b.trees],"moves checked",n,"scored",len(m.cache))
print("ok")
