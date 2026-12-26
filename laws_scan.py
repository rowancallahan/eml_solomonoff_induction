"""How much of y - a - b x1 does a frequency scan sin(c t + d) explain?  t: each true summand of the argument alone, pairs of them, and the best single block of the search's list (with u(x_i) x_j and x_i x_j / x_k added).   python laws_scan.py BLOCK_DIR"""
import sys
import numpy as np,itertools,model as M,infer,laws_oracle as O,json
x=O.x; z=np.load(sys.argv[1] + "/block.npz")
# argument of sin/cos as summands with coefficients; factor in front
A={850090:([("mul",x(1),x(2)),("mul",x(1),x(3)),x(1)],[1,-1,-2.8],x(2)),850125:([x(1),("mul",("sin",x(1)),x(1)),x(2)],[.628,1,-1],None),850140:([("div",("mul",("ln",x(1)),x(2)),x(3))],[1/.328],None),850210:([x(1),("mul",("exp",("sc",x(1),1/2.48)),x(1))],[.777,-1],None),850283:([("div",("mul",x(2),x(3)),x(1)),("div",x(3),x(1))],[1,-.401],None)}
for s,(T,c,fac) in A.items():
    X,y=z[f"{s}_X"],z[f"{s}_y"]; N=len(y); F=M.ev(fac,X,None) if fac else np.ones(N); base=np.c_[np.ones(N),X[:,0]]; Q=np.linalg.qr(base)[0]; r=y-Q@(Q.T@y); rr=r@r
    def r2(phase):  # share of the rest explained by a F sin + b F cos; phase: rows
        a=np.sin(phase)*F; b=np.cos(phase)*F; a=a-(a@Q)@Q.T; b=b-(b@Q)@Q.T; aa,bb,ab=(a*a).sum(1),(b*b).sum(1),(a*b).sum(1); u,v=a@r,b@r; d=aa*bb-ab**2; return np.where(d>1e-9*aa*bb,(u*u*bb-2*u*v*ab+v*v*aa)/np.maximum(d,1e-300),0)/rr
    V=np.array([M.ev(t,X,iter(())) for t in T]); w=lambda v,m=600: np.linspace(.02,1,m)*40/np.ptp(v)
    one=[(r2(w(v)[:,None]*v).max()) for v in V]; two={}
    for i,j in itertools.combinations(range(len(V)),2):
        a,b=w(V[i],160),np.r_[-w(V[j],80)[::-1],0,w(V[j],80)]; two[i,j]=max(r2(q*V[i]+b[:,None]*V[j]).max() for q in a)
    E=[e for e in O.every(range(X.shape[1]))]+infer.simple(X,range(X.shape[1]),N,M.STD)[0]; best=[]
    for e in E:
        v=M.ev(e,X,None)
        if np.isfinite(v).all() and np.ptp(v)>1e-9: best.append((r2(w(v)[:,None]*v).max(),M.show(e)))
    best.sort(reverse=True); full=r2((np.array(c)@V)[None])[0]
    print(s,"true argument %.3f"%full,"| each true summand alone",np.round(one,2),"| pairs",{k:round(float(v),2) for k,v in two.items()},"| best single of the whole list",[(round(float(a),2),b) for a,b in best[:3]],"of",len(best))
