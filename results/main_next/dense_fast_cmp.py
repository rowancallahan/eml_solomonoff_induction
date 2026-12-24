import sys,time; import numpy as np, importlib.util as U
def load(d):
    sys.path.insert(0,d); [sys.modules.pop(k,None) for k in("infer","model")]; import infer; sys.path.pop(0); assert infer.__file__.startswith(d); return infer
A,B=load("/tmp/nx/n2t"),load("/tmp/nx/n3"); g=[0,0]
for N,p in((200,10),(200,40),(100,99),(100,100),(60,150),(1800,10),(1800,300)):
  for sd in(.3,1e-6,30):
    r=np.random.default_rng(N+p); X=r.normal(size=(N,p))*r.uniform(.1,9,p); X[:,1]=X[:,0]*2+1; y=X@r.normal(size=p)+sd*r.normal(size=N); a,b=[I.dense(I.Model(X,y,"normal")) for I in(A,B)]; assert a.trees==b.trees
    e=abs(a.lev-b.lev); f=np.abs(X[:,[t[1] for t in a.trees]]@(a.v[1:]-b.v[1:])).max()/y.std(); print(N,p,sd,"lev",a.lev,"diff",f"{e:.1e}","fit diff",f"{f:.1e}"); g=[max(g[0],e),max(g[1],f)]
print("largest",g)
for N in(1800,8000,30000):
    r=np.random.default_rng(0); X=r.normal(size=(N,10)); y=X[:,0]+r.normal(size=N); m=B.Model(X,y,"normal"); t=time.time(); B.dense(m); print(N,"new secs",round(time.time()-t,3))
