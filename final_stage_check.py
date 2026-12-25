import os; os.environ["OPENBLAS_NUM_THREADS"]="1"
"""Mark A of notes/final_stage.md: python final_stage_check.py DIR base|weak|exp SWEEPS     (needs verify_small.py for the exact probabilities)"""
import sys, time, collections, io, contextlib, numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_small.py")).read().split("# ================ B.")[0]
case=sys.argv[2]; line=[l for l in src.splitlines() if l.startswith("rng = ")][0]
Y=dict(base="3 + .6 * X[:, 0] * X[:, 1] + .6 * rng.standard_normal(30)", weak="3 + .3 * X[:, 0] + .9 * rng.standard_normal(30)", exp="np.exp(.2 + .5 * X[:, 0] - .4 * X[:, 1] ** 2) + .1 * rng.standard_normal(30)")[case]
src=src.replace(line, f"rng = np.random.default_rng(1); X = rng.uniform([.5, .6], [2., 3.], (30, 2)); y = {Y}; y = y - min(0, y.min() - .05)")
exec(src); sys.path[:0]=[sys.argv[1],os.path.dirname(os.path.abspath(__file__))]; import infer, model, final_stage as FS
def shares(tr, key, burn=.2): return [collections.Counter(key(s) for s in t[int(burn*len(t)):]) for t in tr]
def table(tr, P, name, m):
    rep=lambda e: m.rep.get(infer.fkey(infer.ev(e, m.Pf, None)), e); cls={}
    for g,v in P.items(): k=(g[0],tuple(sorted(map(rep,g[1]),key=repr))); cls[k]=cls.get(k,0)+v
    H=shares(tr, lambda s:(s.top,s.trees)); n=np.array([sum(h[g] for g in cls) for h in H]); tot=n.sum()
    out=sum(sum(h.values()) for h in H); T=sorted(cls,key=cls.get)[::-1][:12]; print(f"## {name}: {case}; visits {out}, inside {tot/out:.3f}"); zz=[]
    C={g:np.array([h[g] for h in H]) for g in cls}; w=len(H)
    for g in T:
        sh=C[g].sum()/tot; se=np.sqrt(((C[g]-sh*n)**2).sum()*w/(w-1))/tot; z=(sh-cls[g])/max(se,1e-9); zz.append(z); a,b=[sum(C[g][i::2])/max(1,n[i::2].sum()) for i in (0,1)]; print(f"  {cls[g]:.4f} {sh:.4f} se {se:.4f} z {z:+.1f}  best/empty start {a:.4f}/{b:.4f} {g}")
    print(f"  max|z| {max(map(abs,zz)):.1f}  TV {sum(abs(cls[g]-C[g].sum()/tot) for g in cls)/2:.4f}",flush=True); return cls
f,_=infer.fast(X,y,seed=0); F=sorted(f.finite(),key=lambda s:-s.lp); print(case,len(F),"found, best",F[0].top,F[0].trees,"expanded",f.expanded,flush=True)
t=time.time(); m,tr=FS.final(X,y,F,16,int(sys.argv[3]),5,seed=1); print("final run",round(time.time()-t),"s,",16*5*int(sys.argv[3]),"steps, graphs scored",len(m.cache))
NL=[a for z,t_,a in m.log if t_ and t_[0]!="x"]; IN=[a for z,t_,a in m.log if t_ and t_[0]=="x"]; print("prior draws accepted: inputs",sum(IN),"/",len(IN)," other trees",sum(NL),"/",len(NL))
# exact target of the package on the enumerated graphs, scored by the same fresh model (definition + pointer price)
P=prob({g:own[g]-log(2)*(length(g[1],2,True)-length(g[1],2)) for g in G if np.isfinite(own[g])}); cls=table(tr,P,"posterior",m)
fin={id(s) for s in m.finite({id(s):s for t_ in tr for s in t_}.values())}; T=[[s for s in t_[len(t_)//5:] if id(s) in fin] for t_ in tr]
def miss(found): # share of visits (finite graphs) to graphs outside `found`, with its error over chains
    a=np.array([[sum((s.top,s.trees) not in found for s in t_),len(t_)] for t_ in T],float); u=a[:,0].sum()/a[:,1].sum(); return u,np.sqrt(((a[:,0]-u*a[:,1])**2).sum()*16/15)/a[:,1].sum()
base={(s.top,s.trees) for s in F}; R=sorted(cls,key=cls.get)[::-1]; print("missing mass, all found: %.4f se %.4f"%miss(base)); inside=lambda s:(s.top,s.trees) in cls
T=[[s for s in t_ if inside(s)] for t_ in T]
for k in (1,5): u,se=miss(set(R[k:])); ex=sum(cls[g] for g in R[:k]); print(f"hide best {k}, among enumerated: exact {ex:.4f} estimate {u:.4f} se {se:.4f} z {(u-ex)/se:+.1f}")
N=len(tr[0]); print("over time (quarters of the run after the first fifth): share inside the enumerated graphs, missing mass")
fd=[t_[len(t_)//5:] for t_ in tr]
for q in range(4):
    c=[s for t_ in fd for s in t_[q*len(t_)//4:(q+1)*len(t_)//4]]; f_=[s for s in c if id(s) in fin]; print("  ",round(np.mean([(s.top,s.trees) in cls for s in c]),3),round(np.mean([(s.top,s.trees) not in base for s in f_]),3))
o=collections.Counter((s.top,s.trees) for t_ in fd for s in t_ if (s.top,s.trees) not in cls); print("most visited outside:",[(round(v/sum(map(len,fd)),4),k) for k,v in o.most_common(6)])
per=[np.mean([(s.top,s.trees) in cls for s in t_]) for t_ in fd]; print("inside, chain by chain:",np.round(per,2))
lp=np.array([s.lp for s in F]); ren=np.exp(lp-logsumexp(lp)); V=collections.Counter((s.top,s.trees) for t_ in fd for s in t_ if id(s) in fin); nV=sum(V.values()); b0=(F[0].top,F[0].trees)
bc=np.array([[sum((s.top,s.trees)==b0 for s in t_ if id(s) in fin),sum(id(s) in fin for s in t_)] for t_ in fd],float); u=bc[:,0].sum()/nV; print(f"best of search {b0}: renormalised {ren[0]:.4f}, final stage {u:.4f}, error between chains {np.sqrt(((bc[:,0]-u*bc[:,1])**2).sum()*16/15)/nV:.4f}")
bs=max((s for s in m.finite() ),key=lambda s:s.lp); print("best exact score of the final stage:",(bs.top,bs.trees),"minus search's best",round(bs.lp-m.state(F[0].top,F[0].items()).lp,3)); print("most visited:",[(round(v/nV,4),k) for k,v in V.most_common(5)])
half=[np.array([np.mean([(s.top,s.trees) not in base for s in t_[a*len(t_)//2:(a+1)*len(t_)//2] if id(s) in fin]) for t_ in fd]) for a in (0,1)]; print("missing mass: halves of the run",[round(h.mean(),3) for h in half],"even / odd chains",round(np.mean([h[0::2] for h in half]),3),round(np.mean([h[1::2] for h in half]),3),"chain by chain",np.round(sum(half)/2,2))
