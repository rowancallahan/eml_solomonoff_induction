"""Does the near-tie note lose a finished equation?  Data built to provoke it: one outlier at the largest value of an input drives exp(c*x) towards a spike.  usage: NL python near_crash.py <checkout of the version>    26 December: final-v3 stops in 763 of 1,443 fits, final-v3-fix 46c25c6 in 37, 9db21775 in none (counted then with the assertion caught)."""
import sys,os; sys.path.insert(0,sys.argv[1]); os.chdir(sys.argv[1]); import collections,numpy as np,infer as I,near,rand_diag as RD
C=collections.Counter(); big=[]
for s in range(1500):
    g=np.random.default_rng(s); n=int(g.integers(60,300)); X=g.standard_normal((n,4))*g.uniform(.5,4); y=X[:,1]+g.normal(0,.3,n); y[np.argmax(X[:,0])]+=g.uniform(2,10); m=I.Model(X,y,"normal"); top,t=RD.parse(["exp(c*x1) + x2","exp(c*x1) + x2 + x3","exp(c*x1)","exp(c*sq(x1)) + x2"][s%4])
    best=None
    for k in range(6):
        l,v,_=m.fit(top,t,np.array([c for i,e in enumerate(t) for c in (m.init(e,k) or ())],float))
        if np.isfinite(l) and (best is None or l>best[0]): best=l,v
    if best is None: C["no fit"]+=1; continue
    st=I.State(top,t,best[0],m.lprior(top,t),best[1]); e=np.abs(m.design(t,best[1][1+len(t):])).max(); past=int(e>=1e12); big+=[e]*past
    near.note(m,st,float("inf"),[]); C[past,"ok"]+=1  # a stop here stops the script: that is the failure looked for
print(sys.argv[1][-8:],dict(C)); print("largest entries past the limit", ["%.1g"%q for q in sorted(big)][::max(1,len(big)//12)])
