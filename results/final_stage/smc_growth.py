import os; os.environ["OPENBLAS_NUM_THREADS"]="1"
import sys,time,numpy as np; sys.path[:0]=["/tmp/newlaw/wt/ours","/home/user/eml_solomonoff_induction"]; import infer,smc
from scipy.special import logsumexp
law=sys.argv[1]; M=500; R=8
for p in (2,5,10):
    rng=np.random.default_rng(11); X=rng.uniform(.5,2.5,(60,p)); e=rng.standard_normal(60); y=np.exp(.2+.5*X[:,0]-.4*X[:,1]**2)+.1*e if law=="exp" else 2+.8*np.log(X[:,0])+.4*X[:,1]+.3*e; y=y-min(0,y.min()-.05)
    t=time.process_time(); f,_=infer.fast(X,y,seed=0); ts=time.process_time()-t; ns=len(f.cache); F=sorted(f.finite(),key=lambda s:-s.lp)
    m=smc.Smc(X,y); m.extra=[z for s in F[:30] for z in s.items()]; m.build(); n0=len(m.cache); t=time.process_time(); Q=[smc.smc(m,M,3,seed=s) for s in range(R)]; tq=time.process_time()-t; n=len(m.cache)-n0
    lz=np.array([z for _,z,_ in Q]); Z=np.exp(lz-lz.max()); sd=Z.std(ddof=1)/Z.mean(); tr=[len(b) for *_,b in Q]; steps=M*3*sum(tr); found=logsumexp([m.score(s.top,s.trees).lp for s in F]); b=(F[0].top,F[0].trees)
    print(f"{law} p={p}: search {ts:.1f} s, {ns} scored = {1e3*ts/ns:.1f} ms each, best {b}; SMC {tq/R:.0f} s per run, {np.mean(tr):.0f} temps, {n/R:.0f} new graphs per run = {1e3*tq/max(n,1):.1f} ms each, {1e3*tq/steps:.2f} ms per step | log Z runs {np.round(lz-lz.max(),2)} rel sd {sd:.3f} -> particles for sd .2 about {M*(sd/.2)**2:.0f}; runs that hold search's best {sum(any((s.top,s.trees)==b for s in S) for S,_,_ in Q)}/{R}; found / mean Z {np.exp(found-lz.max())/Z.mean():.2f}",flush=True)
