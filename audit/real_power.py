"""Width and power for a new block of real sets, from the spread seen in the TEST half.  usage: real_power.py OUT.json measured.txt real_map.json"""
import json,sys,numpy as np; sys.path.insert(0,"audit"); import real_grade as R, posterior as PO
E=R.table(json.load(open(sys.argv[1])),"sq"); M=open(sys.argv[2]).read().split(); g=np.random.default_rng(0); c=lambda a:np.array([min(1.,E[a][n]) for n in M]); H=json.load(open("data_real_test/real_sha256.json")); N=json.load(open(sys.argv[3])); wide=np.array([{v:H[f"real_{int(k):02d}.npz"]["p"] for k,v in N.items()}[n]>50 for n in M])
print("rival | sd of the differences, all / p<=50 / p>50 | width of the 95% interval (median) and chance that it excludes 0 when the true difference is .05, half the sets wide, n = 40, 60, 80, 120")
for a in ("lasso_min_x_own","boom5_x_own","operon","pysr_pick","ridge_own"):
    d=c(a)-c("ours"); D=d[wide]-d[wide].mean(),d[~wide]-d[~wide].mean(); o=[]
    for n in (40,60,80,120):
        W=[]
        for _ in range(60): x=np.r_[g.choice(D[0],n//2),g.choice(D[1],n-n//2)]+.05; W.append(np.percentile(PO.error(x),[2.5,97.5]))
        W=np.array(W); o.append("+-%.3f %3.0f%%"%(np.median(W[:,1]-W[:,0])/2,100*(W[:,0]>0).mean()))
    print(a,"%.3f / %.3f / %.3f"%(d.std(ddof=1),d[~wide].std(ddof=1),d[wide].std(ddof=1)),*o,sep=" | ",flush=True)
