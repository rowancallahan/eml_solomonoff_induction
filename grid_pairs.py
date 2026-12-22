"""Method A minus others on the same runs, errors capped at 1, failed = 1, cut equations left out; 90% interval resampling the truths of a suite (random: draws). Better / worse: difference over 1e-3 and 10%. usage: python grid_pairs.py A B [C ..] > notes/grid_mae_pairs.md"""
import json,collections,numpy as np,sys
R=[json.loads(l) for l in open('results/grid_mae.jsonl')]; D=collections.defaultdict(dict)
for r in R: D[r["suite"],r["method"]][r["case"],r["seed"]]=r
rng=np.random.default_rng(0); a=sys.argv[1]
print(f"| {a} minus | suite | runs | MAE in-range | MAE extrapolation | MSE in-range | MSE extrapolation | MAE better/worse in-range, extrapolation |\n|" + "---|" * 8)
for (s,m) in sorted(D):
    if (s,a) not in D or m not in sys.argv[2:]: continue
    K=[k for k in D[s,m] if k in D[s,a] and "cut" not in (D[s,m][k]["status"],D[s,a][k]["status"])]
    if not K: continue
    g=np.array([K.index(next(q for q in K if (q if s=="random" else q[0])==(k if s=="random" else k[0]))) for k in K]); G=np.unique(g); o=[]; W=[]
    for c in("in_","ex","mse_in","mse_ex"):
        x,y=[np.array([min(1,D[s,q][k][c]) if D[s,q][k][c] is not None else np.nan for k in K]) for q in(a,m)]; d=x-y
        sm=np.array([np.nansum(d[g==i]) for i in G]); n=np.array([np.isfinite(d[g==i]).sum() for i in G]); I=rng.integers(len(G),size=(4000,len(G))); b=sm[I].sum(1)/n[I].sum(1); o.append(f"{np.nanmean(d):+.3f} [{np.quantile(b,.05):+.3f}, {np.quantile(b,.95):+.3f}]")
        if c in("in_","ex"): t=np.maximum(1e-3,.1*np.fmax(x,y)); W.append(f"{(d<-t).sum()}/{(d>t).sum()}")
    print(f"| {m} | {s} | {len(K)} | "+" | ".join(o)+" | "+", ".join(W)+" |")
    if any("late_errors" in r for r in D[s,a].values()):  # footnote: the late rows with their real errors
        F=lambda q,k,c: (D[s,q][k].get("late_errors") or D[s,q][k])[c]; v=[np.nanmean([min(1,F(a,k,c))-min(1,F(m,k,c)) for k in K if D[s,m][k][c] is not None]) for c in("in_","ex","mse_in","mse_ex")]; print(f"| {m} (*) | {s} | {len(K)} | "+" | ".join(f"{x:+.3f}" for x in v)+" | late rows with their real errors |")
