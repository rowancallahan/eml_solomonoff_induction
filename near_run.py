"""Trial of near.py on the semi-synthetic laws, normal arm (notes/near_ties.md).  env WT = worktrees (semi: branch real-data; comb: be9cfad8 + notes/combined.patch; host: b3ada31), FAMILY_DIR, SEMI_BASE.
usage: near_run.py run OUT LAWS.. | grade OUT"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["FAMILY"] = "semi_real"; import sys, json, time, subprocess, numpy as np; from multiprocessing.pool import ThreadPool
ME, WT = os.path.abspath(__file__), os.environ["WT"]; sys.path[:0] = [WT + "/semi", os.environ["FAMILY_DIR"]]; os.chdir(WT + "/semi")
def one(s, B):
    np.seterr(all="ignore"); import semi_real as F; D = F.draw(s); X, y, q = D["X"], D["y"], D["meta"]; [sys.modules.pop(k, None) for k in ("model", "infer", "bench_unified", "graph_eml", "bench_suites", "icept")]; sys.path[:0] = [WT + "/comb", os.path.dirname(ME)]
    import infer, bench_unified as U, bench_suites as BS, near, sympy as sp; assert infer.__file__.startswith(WT + "/comb") and "waves" in dir(infer.Peel); t = time.time(); r = U.fit(X, y, "normal", budget=.92 * B)[1]; t1 = time.time(); N = near.note(r["m"], r["st"]); t2 = time.time()
    xs = sp.symbols(f"x1:{q['p'] + 1}", positive=True); ex = lambda f, th: str(BS.sym(f, xs, iter(th)))
    print("ROW " + json.dumps(dict(seed=s, secs=t1 - t, note_secs=t2 - t1, fit=r["noise"], expr=BS.equation(r["st"], q["p"]), K=len(r["st"].trees), lp=r["st"].lp, cached=len(r["m"].cache), text=near.text(N), note=[dict(term=e, alt=[dict(kind=k, expr=ex(f, th), nats=d, r=c) for k, f, th, d, c in A]) for e, _, A in N], **{k: q[k] for k in ("N", "p", "noise", "table", "law")}), default=float))
def run(out, *laws):
    base = int(os.environ["SEMI_BASE"]); done = {json.loads(l)["law"] for l in open(out)} if os.path.exists(out) else set(); os.environ["WT"] = WT; cal = lambda P: float(np.median(P.map(lambda _: (t := time.time(), subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=WT + "/host", capture_output=True, check=True))and (time.time() - t) / 20.3, range(4), chunksize=1)))
    def go(l): p = subprocess.run([sys.executable, "-W", "ignore", ME, "one", str(base + 4 * l), str(120 * H)], capture_output=True, text=True); assert p.returncode == 0, (l, p.stderr[-1500:]); return json.loads(p.stdout.split("ROW ")[1])
    with ThreadPool(4) as P, open(out, "a") as f:
        H = cal(P); print("host factor", H, flush=True)
        for r in P.imap_unordered(go, [int(l) for l in laws if int(l) not in done]): f.write(json.dumps(r | dict(host=H)) + "\n"); f.flush(); print(r["law"], r["table"], round(r["secs"]), round(r["note_secs"], 2), r["text"][:-1], flush=True)
        print("host factor after", cal(P), "FINISHED", flush=True)
def job(r):  # right = as in semi_run.grade; named = an alternative term of the note is, by the same matching, a detectable planted term that the equation misses
    np.seterr(all="ignore"); import semi_run as S, semi_real as F, family_grade as G, new_law_run as W; D = F.draw(r["seed"]); T = D["meta"]["terms"]; X = D["Xt"][:600]; xs = G.syms(D["meta"]["p"])
    if any(F.value(t, X).std() == 0 for t in T): return None
    def got(text): return {i for t in G.summands(W.parse(S.same(text, D), "", xs)) if t.free_symbols for i, c in (G.match(t, xs, X, T) or {}).items() if abs(c) * F.value(T[i], X).std() > 1e-6 * D["ft"].std()}
    g = G.grade(S.same(r["expr"], D), D); miss = {i for i, t in enumerate(T) if t["seen"]} - got(r["expr"]); A = [a for n in r["note"] for a in n["alt"]]; hit = sorted(miss & set().union(*[got('1e3*(' + a["expr"] + ')') for a in A])) if miss and A else []
    return dict(law=r["law"], table=r["table"], right=bool(g["right"]), missed=len(miss), false=g["false"], lines=len(r["note"]), named=hit, copies=sum(all(a["r"] > 1 - 1e-9 for a in n["alt"]) for n in r["note"]), note_secs=r["note_secs"], K=r["K"], truth=[(t["kind"], [j + 1 for j in t["inputs"]], t["seen"]) for t in T])
def grade(out):
    from multiprocessing import Pool
    with Pool(4) as P: E = [e for e in P.map(job, map(json.loads, open(out)), chunksize=2) if e]
    json.dump(E, open(out.replace(".jsonl", "_graded.json"), "w")); W = [e for e in E if not e["right"]]; R = [e for e in E if e["right"]]; f = lambda Q, k: f"{sum(map(k, Q))} of {len(Q)} = {np.mean(list(map(k, Q))):.0%}" if Q else "-"
    from scipy.stats import binomtest as B; c = lambda Q: B(sum(e["lines"] > 0 for e in Q), len(Q)).proportion_ci(.8, "wilson"); w, g = c(W), c(R); print(f"WARNING MARK: wrong laws 80% {w.low:.3f} to {w.high:.3f}, right laws {g.low:.3f} to {g.high:.3f}:", "MET" if w.low >= .4 and g.high <= .2 else "NOT MET")
    print(len(E), "laws; wrong", len(W), "right", len(R)); print("names a missed term, of the wrong laws:", f(W, lambda e: bool(e["named"]))); print("  of the wrong laws with a missed term:", f([e for e in W if e["missed"]], lambda e: bool(e["named"])))
    print("speaks, wrong laws:", f(W, lambda e: e["lines"] > 0), "| right laws (needless):", f(R, lambda e: e["lines"] > 0), "| without lines on exact copies only:", f(R, lambda e: e["lines"] > e["copies"])); print("lines per equation: median, mean, 90%, max", *[q([e["lines"] for e in E]) for q in (np.median, np.mean, lambda v: np.percentile(v, 90), max)]); print("seconds: median, 90%, max", *[np.round(np.percentile([e["note_secs"] for e in E], q), 2) for q in (50, 90, 100)])
if __name__ == "__main__": one(int(sys.argv[2]), float(sys.argv[3])) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
