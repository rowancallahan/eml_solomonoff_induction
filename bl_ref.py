"""Reference packages on bench_linreg (12 regimes x 5 seeds): susieR (L=10, PIP>.5), susieR + all pairwise products, BoomSpikeSlab (prob>.5).
usage: python bl_ref.py METHODS(susier,susier_pairs,susier_Lp,boom) >> results/bl_ref_linreg.jsonl   (needs conda env `ref`: Rscript with susieR, BoomSpikeSlab)"""
import os, sys, json, time, subprocess, tempfile, numpy as np
import bench_linreg as L
RS = os.environ.get("RSCRIPT", os.path.expanduser("~/miniconda/envs/ref/bin/Rscript"))
R = {"susier": 'library(susieR); f <- susie(X, y, L=10); s <- which(f$pip > .5); b <- coef(f)[-1]; p <- f$pip',
     "susier_Lp": 'library(susieR); f <- susie(X, y, L=max(10, K %/% 10)); s <- which(f$pip > .5); b <- coef(f)[-1]; p <- f$pip',  # L = max(10, p/10) as in the port
     "boom": 'library(BoomSpikeSlab); f <- lm.spike(y ~ X, niter=3000, expected.model.size=5, ping=0); B <- f$beta[-(1:500), -1, drop=FALSE]; p <- colMeans(B != 0); s <- which(p > .5); b <- colMeans(B)'}
def fit(m, X, y):  # returns (selected column indices, posterior-mean coefs there, intercept irrelevant: refit by mean residual)
    d = tempfile.mkdtemp(); X.ravel(order="F").tofile(f"{d}/X"); y.tofile(f"{d}/y"); N, K = X.shape
    code = f'N<-{N}; K<-{K}; X<-matrix(readBin("{d}/X","double",N*K),N,K); y<-readBin("{d}/y","double",N); {R[m]}; write.table(cbind(s-1,b[s],p[s]),"{d}/out",row.names=FALSE,col.names=FALSE)'
    subprocess.run([RS, "-e", code], check=True, capture_output=False); o = np.loadtxt(f"{d}/out", ndmin=2).reshape(-1, 3)
    assert (o[:, 2] > .5).all(); return o[:, 0].astype(int), o[:, 1]
def job(m, reg, seed):
    X, y, Xt, yt, beta, gamma = L.sim(seed=seed, **L.REGIMES[reg]); N, p = X.shape; t = time.time()
    if m == "susier_pairs": ia, ib = np.triu_indices(p, 1); F = lambda A: np.c_[A, A[:, ia] * A[:, ib]]
    else: F = lambda A: A
    S, c = fit("susier" if m == "susier_pairs" else m, F(X), y); secs = time.time() - t
    lin = S < p; bh = np.zeros(p); bh[S[lin]] = c[lin]; P = S[~lin] - p; Pc = c[~lin]
    top = np.argmax(np.abs(Pc)) if len(P) else None; gh = None if top is None else (int(ia[P[top]]), int(ib[P[top]]), float(Pc[top])); nl = max(0, len(P) - 1)
    pred = lambda A: A @ bh + sum(cc * A[:, ia[k]] * A[:, ib[k]] for k, cc in zip(P, Pc))
    pr = pred(Xt) + np.mean(y - pred(X)); sc = L.score(beta, bh, gamma, gh); sc["interaction"] = None if sc["interaction"] is None else bool(sc["interaction"]); sc["fp"] += nl
    return json.dumps(dict(regime=reg, p=p, N=N, seed=seed, method=m, secs=secs, r2_test=float(1 - np.mean((yt - pr) ** 2) / np.var(yt)), n_other_terms=nl, **sc), default=float)
if __name__ == "__main__":
    for m in sys.argv[1].split(","):
        for reg, cfg in L.REGIMES.items():
            if m == "susier_pairs" and not (cfg["p"] <= 250 or cfg.get("N", 2000) == 50): continue
            for s in range(5): print(job(m, reg, s), flush=True)
