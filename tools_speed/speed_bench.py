"""Speed surrogate (notes/speed.md). One SRBench problem per process, hard wall-clock cap; rows as srbench.py's plus state diagnostics.
usage: SRB=<srbench worktree> python speed_bench.py one CODE_DIR problem CAP [fit budget] [noise]   |   python speed_bench.py tab rows.jsonl ..."""
import os, sys, json, time, signal
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import numpy as np

def one(code, name, cap, budget=None, noise=0.):
    os.chdir(os.environ["SRB"]); sys.path[:0] = [code, os.getcwd()]; import srbench as S, sympy as sp, bench_unified as U; eq = U.equation if hasattr(U, "equation") else __import__("bench_suites").equation
    X, y, Xt, yt, ft, truth, s = S.load(name, float(noise), 0); t = time.time(); base = dict(problem=name, p=len(s), noise=float(noise), cap=float(cap), budget=budget and float(budget), code=code.rstrip("/").split("/")[-1])
    def out(*a): print(json.dumps(base | dict(capped=True, secs=None, acc=False, solved=False, r2_test=None)), flush=True); os._exit(0)
    signal.signal(signal.SIGALRM, out); signal.alarm(int(float(cap)) + 5)
    _, d = U.fit(X, y, "normal", **(dict(budget=float(budget)) if budget else {})); secs = time.time() - t; signal.alarm(0); st, m = d["st"], d["m"]
    mu = np.nan_to_num(np.asarray(U.pred(st, Xt), float), nan=0, posinf=0, neginf=0); model = sp.sympify(eq(st, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(s)})
    print(json.dumps(base | dict(capped=False, secs=round(secs, 1), r2_test=float(S.r2(yt, mu)), acc=bool(S.r2(yt, mu) > .999), solved=bool(S.solved(truth, model)[0]), key=U.key(st), model=str(model), truth=str(truth), r2_clean=float(S.r2(ft, mu)), nonfinite=bool(not np.isfinite(np.asarray(U.pred(st, Xt), float)).all()), rss_mb=__import__("resource").getrusage(0).ru_maxrss // 1024, lp=round(st.lp, 2), K=len(st.trees),
                                 bits=round(float(U.G.bits(st.trees, X.shape[1])), 1), rule=d["noise"], expanded=d.get("expanded"), sweeps=d.get("sweeps"), n_scored=d.get("n_scored")), default=lambda o: o.item()), flush=True)

def tab(*files):
    print("| variant | n | capped | median s | R2>.999 | solved | median bits | median lp | states scored |\n|" + "---|" * 9)
    for f in files:
        R = list({r["problem"]: r for r in map(json.loads, open(f))}.values()); D = [r for r in R if not r["capped"]]; med = lambda k: f"{np.median([r[k] for r in D]):.1f}" if D else "-"
        print(f"| {os.path.basename(f)[:-6]} | {len(R)} | {len(R) - len(D)} | {np.median([r['secs'] or r['cap'] for r in R]):.1f} | {sum(r['acc'] for r in R)} | {sum(r['solved'] for r in R)} | {med('bits')} | {med('lp')} | {med('n_scored')} |")

if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
