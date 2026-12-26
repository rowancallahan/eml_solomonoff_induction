"""The 25 open sets with more than 50 inputs (real_loss.py): what a linear-only option of our own theory would give.  Arms: map = best linear equation (class Linear, linear_only of final-v3-fix); avg = posterior average over all linear equations that search scored; all = every input, small normal coefficients, on y;
choose = our stored equation or the all-inputs line under the same noise model, whichever has the higher evidence (prior odds 1 : 1).   usage: python real_linear_only.py rows OUT.json [SECONDS] | report OUT.json LOSS_ROWS.json    env as real_loss.py, V3: checkout of final-v3-fix"""
import os, sys, json, time, numpy as np, real_loss as L; from multiprocessing import get_context; from scipy.special import logsumexp; V3 = os.environ["V3"]
def folds(name, src, R):
    if src == 3: return L.blocks(R["q"], name)
    os.chdir(L.RD); sys.path[:0] = [L.RD, L.RD + "/audit"]; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if src == 2 else {}; M = __import__("real_new" if src else "real_cv"); return [M.split(name, f"f{k}") for k in range(5)]
def job(a):
    np.seterr(all="ignore"); name, src, R, k, B = a; X, y, Z, z = folds(name, src, R)[k]
    r = R["ours"][k]; import importlib.util
    for m in ("infer", "model", "icept", "graph_eml", "bench_unified"): sys.modules.pop(m, None)
    sys.path.insert(0, V3); os.chdir(V3); import infer as I; assert I.__file__.startswith(V3)
    t = time.time(); m, _ = I.fast(X, y, linear_only=True, budget=B); C = [s for s in m.cache.values() if np.isfinite(s.lp)]; lp = np.array([s.lp for s in C]); w = np.exp(lp - logsumexp(lp)); f = lambda s: s.v[0] + Z[:, [e[1] for e in s.trees]] @ s.v[1:] if s.trees else np.full(len(z), s.v[0])
    b = C[int(np.argmax(lp))]; al = next(s for s in C if len(s.trees) == m.p); P = dict(map=f(b), avg=sum(q * f(s) for q, s in zip(w, C) if q > 1e-12), all=f(al)); secs = time.time() - t
    if src == 3: lead, d = r["lead"], r["dense"]; line = d["b0"] + Z @ np.array(d["b"]); line = np.exp(line) if d["ln"] else line
    else: o = r["out"]["ours"]; d = I.dense(I.Model(X, y, o["noise"], I.SHARE)); lead = d.lev - o["lp"]; line = f(d); line = np.exp(line) if d.top else line
    if lead > 0: P["choose"] = line
    print(name, k, f"{secs:.0f} s", flush=True); return dict(set=name, src=src, fold=k, secs=secs, lead=float(lead), kmap=len(b.trees), wall=float(w[C.index(al)]), wmax=float(w.max()), n_cache=len(C), base=float(((z - y.mean()) ** 2).sum()), sse={a: float(((p - z) ** 2).sum()) for a, p in P.items()})
if __name__ == "__main__":
    if sys.argv[1] == "rows":
        W = {r["set"] for r in json.load(open(os.environ["LOSS"])) if r["p"] > 50}; B = float(sys.argv[3]) if len(sys.argv) > 3 else 150.; J = [(n, s, R, k, B) for n, s, R in L.jobs() if n in W for k in range(5)]; print(len(J), "fits", flush=True)
        with get_context("spawn").Pool(4, maxtasksperchild=1) as P, open(sys.argv[2], "a") as o:
            for r in P.imap_unordered(job, J, chunksize=1): o.write(json.dumps(r) + "\n"); o.flush()
    if sys.argv[1] == "report":
        sys.path.insert(0, f"{L.GA}/audit"); import posterior as PO; A = {}
        for r in json.load(open(sys.argv[3])): A[r["set"], r["fold"]] = r
        G = {}
        for l in open(sys.argv[2]): r = json.loads(l); q = A[r["set"], r["fold"]]; assert abs(q["base"] / r["base"] - 1) < 1e-9; s = q["sse"] | r["sse"]; s["choose"] = r["sse"].get("choose", q["sse"]["ours"]); s["choose_cut"] = r["sse"]["choose"] if r["lead"] > 0 else q["sse"]["cut"]; G.setdefault(r["set"], []).append(dict(r, sse=s, p=q["p"], n=q["n"]))
        L_ = [v for n, v in G.items() if n not in ("degelder",)]; assert all(len(v) == 5 for v in L_); e = lambda v, m: min(1., sum(r["sse"][m] for r in v) / sum(r["base"] for r in v)); iv = lambda d: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*np.percentile(PO.error(d), [50, 2.5, 97.5])); K = ["ours", "cut", "choose", "choose_cut", "map", "avg", "all", "lasso"]
        print(len(L_), "sets with more than 50 inputs"); print("| arm | error | ours - it | it - lasso | share of the gap closed | former TEST 9: error |\n|" + "---|" * 6); T = [v for v in L_ if v[0]["src"] == 3]; M = {m: np.array([e(v, m) for v in L_]) for m in K}; gap = (M["ours"] - M["lasso"]).mean()
        for m in K: print(f"| {m} | {M[m].mean():.3f} | {iv(M['ours'] - M[m])} | {iv(M[m] - M['lasso'])} | {(M['ours'] - M[m]).mean() / gap:.0%} | {np.mean([e(v, m) for v in T]):.3f} |")
        print("avg against map:", iv(M["map"] - M["avg"]), "| seconds, max", round(max(r["secs"] for v in L_ for r in v)), "| line leads in", sum(r["lead"] > 0 for v in L_ for r in v), "of", 5 * len(L_)); print("| set | N | p | terms of map | weight of the all-inputs state | weight of map | line leads | " + " | ".join(K) + " |")
        for v in L_: print(f"| {v[0]['set'][:28]} | {v[0]['n']} | {v[0]['p']} | {[r['kmap'] for r in v]} | {np.mean([r['wall'] for r in v]):.2f} | {np.mean([r['wmax'] for r in v]):.2f} | {sum(r['lead'] > 0 for r in v)} | " + " | ".join(f"{e(v, m):.3f}" for m in K) + " |")
