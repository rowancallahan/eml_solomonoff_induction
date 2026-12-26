"""2 x 2: prior on the set (T today / A theta and w unknown) x coefficients (g / i: independent, total signal unknown). Parallel tempering on the evidence, 6 temperatures; p = 60 plain inputs, 3 = signal variance / noise."""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys, numpy as np; from math import lgamma, log; from scipy.special import logsumexp; from multiprocessing import Pool
RHO=np.array([.1,.3,1,3,10,30]); BETA=[1,.7,.45,.25,.1,0]
def prior(p,K,a): return lgamma(K+1)+K*log(.5/p)-(K+1)*log(2) if a=="T" else -log((K+1)**2*(K+2))-lgamma(p+1)+lgamma(K+1)+lgamma(p-K+1)
def evid(Z,y,S,c):
    N,p=Z.shape; K=len(S); tss=y@y; A=Z[:,S]
    if K==0: return 0.,np.zeros(0)
    if c=="g":
        if K>=N-1: return -np.inf,np.zeros(K)
        b=np.linalg.solve(A.T@A,A.T@y); rss=tss-y@A@b; return (N-1-K)/2*np.log1p(N)-(N-1)/2*np.log1p(N*rss/tss),b*N/(1+N)
    d,V=np.linalg.eigh(A.T@A); d=np.maximum(d,0); q=V.T@(A.T@y); t=np.minimum(1,RHO/K)[:,None]; m=t/(1+t*d); l=-np.log1p(t*d).sum(1)/2-(N-1)/2*np.log((tss-(m*q*q).sum(1))/tss)
    return logsumexp(l)-log(6),V@((np.exp(l-logsumexp(l))@m)*q)
def pt(Z,y,arm,n,r):
    N,p=Z.shape; st=[]
    for i,_ in enumerate(BETA): on=np.zeros(p,bool); on[:(p if arm[1]=="i" else 8)*(i%2)]=1; st.append([on,prior(p,on.sum(),arm[0]),*evid(Z,y,np.flatnonzero(on),arm[1])])
    best=max(st,key=lambda s:s[1]+s[2]); M=np.zeros((2,p)); ks=np.zeros(2); c=np.zeros(2)
    for i in range(n):
        for s,be in zip(st,BETA):
            o=s[0].copy()
            if r.random()<.4 and 0<o.sum()<p: o[r.choice(np.flatnonzero(s[0]))]=0; o[r.choice(np.flatnonzero(~s[0]))]=1
            else: j=r.integers(p); o[j]=~o[j]
            pr=prior(p,int(o.sum()),arm[0]); e,b=evid(Z,y,np.flatnonzero(o),arm[1])
            if e>-np.inf and log(r.random())<pr-s[1]+be*(e-s[2]): s[:]=o,pr,e,b
            if s[1]+s[2]>best[1]+best[2]: best=list(s)
        for k in range(len(BETA)-1):
            if log(r.random())<(BETA[k]-BETA[k+1])*(st[k+1][2]-st[k][2]): st[k],st[k+1]=st[k+1],st[k]
        if i>=n//5: h=int(i>=n*.6); s=st[0]; M[h,s[0]]+=s[3]; ks[h]+=s[0].sum(); c[h]+=1
    return best,M/c[:,None],ks/c
def job(a):
    truth,N,seed=a; p=60; r=np.random.default_rng(1000*seed+N); X=r.normal(size=(N,p)); mu,sd=X.mean(0),X.std(0); Z=(X-mu)/sd; c=np.zeros(p); g=r.normal(size=p)
    if truth!="dense": c[:3]=r.choice([-1,1],3)
    if truth=="dense": c=g*(3/60)**.5
    if truth=="both": c[3:]=g[3:]*(3/57)**.5
    y=X@c+r.normal(size=N); y0=y.mean(); T=r.normal(size=(2000,p)); f=T@c; E=lambda b: float(np.mean((y0+(T-mu)/sd@b-f)**2)/(c@c)); out=[]
    for arm in ("Tg","Ti","Ag","Ai"):
        B,M,k=pt(Z,y-y0,arm,3000,r); m=np.zeros(p); m[B[0]]=B[3]; out+=[E(m),E(M.mean(0)),abs(E(M[0])-E(M[1])),B[0].sum(),k.mean()]
    return a,out+[E(evid(Z,y-y0,np.arange(p),"i")[1])]
if __name__=="__main__":
    J=[(t,N,s) for N in (40,100,200) for t in ("sparse","dense","both") for s in range(int(sys.argv[1]))]
    with Pool() as P: R=P.map(job,J,chunksize=1)
    for t in ("sparse","dense","both"):
        for N in (40,100,200):
            m=np.mean([o for a,o in R if a[:2]==(t,N)],0); print(t,N,"all inputs %.3f"%m[-1])
            for i,a in enumerate(("Tg","Ti","Ag","Ai")): print("   ",a,"best %.3f average %.3f (halves differ %.3f) K best %.1f, mean %.1f"%tuple(m[5*i:5*i+5]))
