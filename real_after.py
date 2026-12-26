"""Small effects of every input beside or instead of our stored equation, on the open real DEVELOPMENT sets only (103 measured; the 21 former TEST sets are not touched).  No new equation is searched; marks: notes/real_after.md.
A today's stored equation | B A + background after the search (true-sampler 79182506: normal noise and linear output only, else A) | C the line of many small effects under the equation's noise model INSTEAD of it, where its evidence is above logZ | D posterior average over linear equations (class Linear)
E A + D fitted to the training residuals of A | F stored lasso on x.      usage: python real_after.py rows OUT.jsonl | report OUT.jsonl     env RD: checkout of real-data, TS: of true-sampler 79182506, GA: of grid-audit (posterior.py)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, json, glob, time, collections, warnings, numpy as np; from multiprocessing import get_context; RD, TS, GA = os.environ["RD"], os.environ["TS"], os.environ["GA"]; UCI = {"uci_yacht", "uci_auto_mpg"}  # their host is not reachable here
def jobs():
    sys.path.insert(0, RD); from real_table import SIM; sys.path.remove(RD); J = []
    for d, src in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):
        G = collections.defaultdict(lambda: dict(ours={}, lasso={})); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"{RD}/results/{d}/*.jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        for f in fs:
            for r in map(json.loads, open(f)):
                if r["split"][0] == "f" and r["method"] in ("ours", "lasso"): G[r["dataset"]][r["method"]].setdefault(int(r["split"][1]), r)
        J += [(n, src, v) for n, v in G.items() if n not in SIM]
    assert len(J) == 103 and all(len(v[m]) == 5 for _, _, v in J for m in v); return [(n, s, v["ours"][k], v["lasso"][k], k) for n, s, v in J if n not in UCI for k in range(5)]
def job(a):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore"); name, src, r, l, k = a; os.chdir(RD); sys.path[:0] = [RD, RD + "/audit"]; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if src == 2 else {}
    X, y, Z, z = __import__("real_new" if src else "real_cv").split(name, f"f{k}"); [sys.modules.pop(m, None) for m in ("infer", "model", "icept", "graph_eml", "bench_unified")]; sys.path.insert(0, TS); os.chdir(TS); import model as M, infer as I, background as B, bench_unified as U; from rand_diag import parse; from scipy.special import logsumexp; assert I.__file__.startswith(TS)
    t0 = time.time(); o = r["out"]["ours"]; top, T = parse(o["key"]); v = np.array(o["v"], float); fin = lambda p: bool(np.isfinite(p).all()); mean = np.full(len(z), y.mean()); P, t = {}, 0.; st = M.State(top, T, 0, 0, v); A, fit = np.array(o["pred"], float), np.array(o["fit"], float)
    q = U.pred(st, Z); assert fin(q) == fin(A) and (not fin(A) or np.allclose(q, A, rtol=1e-6, atol=1e-6 * y.std())), (name, k, "stored equation read wrongly"); assert fin(fit); P["A"] = A if fin(A) else mean; P["B"] = P["A"]
    if o["noise"] == "normal" and not top:  # as background_after.py
        b = B.Background(X, .5); L = []
        for g in (0., *M.BGRID): m = I.Model(X, y, prior=dict(g="hyper")); b.whiten(m, g, y); lev, v2, _ = m.fit(0, T, v[1 + len(T):]) if T else (m.score(0, []).lev, m.score(0, []).v, 0); L.append((lev, g, v2))
        _, t, v2 = max(L, key=lambda q: q[0])
        if t: s2 = M.State(0, T, 0, 0, v2); u = b.effects(t, y - U.pred(s2, X)) * b.ok / b.sd / np.sqrt(b.ok.sum()); q = U.pred(s2, Z) + (Z - b.mu) @ u; P["B"] = q if fin(q) else mean
    lin = lambda s, W: s.v[0] + W[:, [e[1] for e in s.trees]] @ s.v[1:] if s.trees else np.full(len(W), s.v[0])
    d = I.dense(I.Model(X, y, o["noise"])); lead = float(d.lev - o["other"][2]); q = lin(d, Z); P["C"] = (np.exp(q) if d.top else q) if lead > 0 else P["A"]
    def average(w): m, _ = I.fast(X, w, linear_only=True, budget=150.); C = [s for s in m.cache.values() if np.isfinite(s.lp)]; lp = np.array([s.lp for s in C]); c = np.exp(lp - logsumexp(lp)); return sum(a * lin(s, Z) for a, s in zip(c, C) if a > 1e-12)
    P["D"] = average(y); P["E"] = P["A"] + average(y - fit); P["F"] = np.array(l["out"]["lasso"]["pred"], float); P["C"] = P["C"] if fin(P["C"]) else mean; assert all(map(fin, P.values())), (name, k, [a for a in P if not fin(P[a])])
    print(name, k, f"{time.time() - t0:.0f} s", flush=True); return dict(set=name, src=src, fold=k, n=len(y), p=X.shape[1], noise=o["noise"], top=top, K=len(T), t=float(t), lead=lead, base2=float(((z - y.mean()) ** 2).sum()), base1=float(np.abs(z - np.median(y)).sum()), sq={a: float(((p - z) ** 2).sum()) for a, p in P.items()}, ab={a: float(np.abs(p - z).sum()) for a, p in P.items()}, far={a: float(np.abs(p - y.mean()).max() / y.std()) for a, p in P.items()})
def report(f):
    sys.path.insert(0, f"{GA}/audit"); import posterior as PO; G = collections.defaultdict(list); [G[r["set"]].append(r) for r in map(json.loads, open(f))]; assert len(G) == 101 and all(len(v) == 5 for v in G.values()); L = list(G.values()); big = lambda v: max(r["p"] for r in v) > 50; N = "ABCDEF"
    V = [("all", L), ("p > 50", [v for v in L if big(v)]), ("p <= 50", [v for v in L if not big(v)]), ("p >= N/5", [v for v in L if any(r["p"] >= r["n"] / 5 for r in v)])]; iv = lambda d, q=80: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*np.percentile(PO.error(d), [50, 50 - q / 2, 50 + q / 2])); S = {}
    for w, e, b in (("squared", "sq", "base2"), ("absolute", "ab", "base1")):
        print(f"\n## {w} error, cap 1 per set; differences [80%]\n| sets | n | " + " | ".join(N) + " | " + " | ".join(f"{a} - A" for a in "BCDE") + " | A - F | B - F | E - F |\n|" + "---|" * 15)
        for t, W in V: Q = {a: np.array([min(1., sum(r[e][a] for r in v) / sum(r[b] for r in v)) for v in W]) for a in N}; S[w, t] = Q; print(f"| {t} | {len(W)} | " + " | ".join(f"{Q[a].mean():.3f}" for a in N) + " | " + " | ".join(iv(Q[a] - Q["A"]) for a in "BCDE") + " | " + " | ".join(iv(Q[a] - Q["F"]) for a in "ABE") + " |")
    R = [r for v in L for r in v]; print("\nfolds with a prediction more than 10 sd from the mean:", {a: sum(r["far"][a] > 10 for r in R) for a in N}, "of", len(R)); print("B can act in", sum(r["noise"] == "normal" and not r["top"] for r in R), "folds, on in", sum(r["t"] > 0 for r in R), "| C leads in", sum(r["lead"] > 0 for r in R))
    Q = S["squared", "all"]; lo, hi = np.percentile(PO.error(Q["B"] - Q["A"]), [10, 90]); s, g = S["squared", "p <= 50"], S["squared", "p > 50"]; loss, gap = (s["B"] - s["A"]).mean(), [(g[a] - g["F"]).mean() for a in "AB"]
    print(f"\nMARK 1, B better than A, 80% interval without 0: {'met' if hi < 0 else 'FAILED'} [{lo:+.4f}, {hi:+.4f}]\nMARK 2, p <= 50, B - A at most .005: {'met' if loss <= .005 else 'FAILED'} {loss:+.4f}\nMARK 3, p > 50, gap to lasso at least halved: {'met' if gap[1] <= gap[0] / 2 else 'FAILED'} {gap[0]:+.4f} -> {gap[1]:+.4f}")
    print("\n| set, p > 50 | N | p | noise folds normal | background on | C leads | " + " | ".join(N) + " |\n|" + "---|" * 12); [print(f"| {v[0]['set'][:30]} | {v[0]['n']} | {v[0]['p']} | {sum(r['noise'] == 'normal' and not r['top'] for r in v)} | {sum(r['t'] > 0 for r in v)} | {sum(r['lead'] > 0 for r in v)} | " + " | ".join(f"{g[a][i]:.3f}" for a in N) + " |") for i, v in enumerate(V[1][1])]
if __name__ == "__main__":
    if sys.argv[1] == "report": report(sys.argv[2]); sys.exit()
    J = jobs(); J = J[:: int(sys.argv[3])] if len(sys.argv) > 3 else J; F = sys.argv[2]; done = {(r["set"], r["fold"]) for r in map(json.loads, open(F))} if os.path.exists(F) else set(); J = [j for j in J if (j[0], j[4]) not in done]; print(len(J), "folds to do", flush=True)
    with get_context("spawn").Pool(4, maxtasksperchild=1) as Q, open(F, "a") as o:
        for r in Q.imap_unordered(job, J, chunksize=1): o.write(json.dumps(r) + "\n"); o.flush()
