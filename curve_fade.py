"""Does the influence of w fade with N?  python curve_fade.py CURVE_FAMILY.json   GA = checkout of grid-audit.  Changed answers against N, borderline terms (true terms with t within -1 .. +2 of sqrt(2 ln p)), p, noise."""
import os, sys, json; sys.path[:0] = [os.environ["GA"] + "/audit"]
import numpy as np, family as F, scipy.optimize as so
T=json.load(open(sys.argv[1])); V=[y["v"] for y in T[0]]; j=V.index("0.5") if "0.5" in V else V.index(".5"); R=[]
for t in T:
    a=t[0]
    if a["cell"]=="N": continue
    M=F.draw(a["seed"])["meta"]; tt=np.array([abs(q["t"]) for q in M["terms"]]); c=np.sqrt(2*np.log(a["p"])); R.append((a["N"],a["p"],len(tt),((tt>c-1)&(tt<c+2)).sum(),t[j]["idx"]!=0,a["noise"],a["mse_in"]-t[j]["mse_in"]))
R=np.array(R,float); g=lambda k:R[k]
print("N group | sets | mean p | mean terms | mean borderline terms | changed answers | changed per borderline term | error gain at 1/2")
for n,k in (("<=100",R[:,0]<=100),("101-200",(R[:,0]>100)&(R[:,0]<=200)),(">200",R[:,0]>200)): q=R[k]; print(n,len(q),*[round(q[:,i].mean(),2) for i in (1,2,3,4)],round(q[:,4].sum()/q[:,3].sum(),3),round(q[:,6].mean(),4))
print("by number of borderline terms:"); 
for lo,hi in ((0,0),(1,1),(2,3),(4,99)): q=R[(R[:,3]>=lo)&(R[:,3]<=hi)]; print(lo,hi,len(q),"changed",round(q[:,4].mean(),2),"| N<=200:",round(q[q[:,0]<=200][:,4].mean(),2),"N>200:",round(q[q[:,0]>200][:,4].mean(),2))
X=np.c_[np.ones(len(R)),np.log(R[:,0]/150),np.log(R[:,1]/100),np.log(R[:,5]),np.log(R[:,2])]; y=R[:,4]
f=lambda b,X:np.logaddexp(0,-(2*y-1)*(X@b)).sum()+.01*(b[1:]**2).sum()
for nm,c in (("log N alone",[0,1]),("log N, log p, log noise, log terms",[0,1,2,3,4])): r=so.minimize(f,np.zeros(len(c)),args=(X[:,c],)); se=np.sqrt(np.diag(r.hess_inv)); print(nm,"| coefficient of log N %.2f +- %.2f"%(r.x[1],se[1]))
