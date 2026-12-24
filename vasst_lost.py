"""Why main-next lost sets that a331ec8 had right: the same sets, one at a time on one host, three arms: old = a331ec8, half = main-next (w = 1/2), own = main-next with the old share (w = W0).   OLD, NEW = checkouts, GA.   python vasst_lost.py OUT.jsonl KEY.. | report OUT.jsonl
Every answer is scored under both priors by main-next's model: if the old answer has the higher posterior at w = 1/2, the search missed it; if lower, the prior chose the other one."""
import os, sys, json, subprocess; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
ARMS = dict(old=("OLD", None), half=("NEW", None), own=("NEW", "W0"))
def one(arm, k):
    import vasst_data as V; c, w = ARMS[arm]; c = os.path.abspath(os.environ[c]); sys.path[:0] = [c]; import infer, model, bench_unified as U, decide as E; assert infer.__file__.startswith(c + "/"); D = V.draw("paper", k)
    r = U.fit(D["X"], D["y"], "normal", budget=200., seed=0, max_gb=8, **(dict(w=getattr(model, w)) if w else {}))[1]; st = r["st"]; return dict(key=k, arm=arm, secs=round(r["secs"], 1), noise=r["noise"], top=st.top, trees=repr(st.trees), n_scored=r["n_scored"], lp=float(st.lp), expr=E.eq(st, D["X"].shape[1], D["X"]))
def score(k, rows):
    import ast, vasst_data as V; sys.path[:0] = [os.environ["NEW"]]; import model as M; D = V.draw("paper", k); return [r | {f"lp_{n}": float(M.Model(D["X"], D["y"], r["noise"], w).score(r["top"], ast.literal_eval(r["trees"])).lp) for n, w in (("half", M.SHARE), ("own", M.W0))} | {"right": bool(V.grade("paper", k, r["expr"])["right"])} for r in rows]
if __name__ == "__main__":
    if sys.argv[1] == "one": print(json.dumps(one(*sys.argv[2:])))
    elif sys.argv[1] == "score": print(json.dumps(score(sys.argv[2], json.load(sys.stdin))))
    elif sys.argv[1] == "report":
        for l in open(sys.argv[2]): r = json.loads(l); print(f"{r['key']:10} {r['arm']:5} right {r['right']!s:5} {r['secs']:6} s scored {r['n_scored']:8} {r['noise']} lp at w=1/2 {r['lp_half']:.1f}, at W0 {r['lp_own']:.1f}  {r['expr'][:90]}")
    else:
        go = lambda *a, **q: (p := subprocess.run([sys.executable, os.path.abspath(__file__), *a], capture_output=True, text=True, **q), p.returncode == 0 or sys.exit(p.stderr[-1500:]))[0].stdout.splitlines()[-1]
        for k in sys.argv[2:]:
            R = [json.loads(go("one", a, k)) for a in ARMS]
            with open(sys.argv[1], "a") as f: [print(json.dumps(r), file=f) for r in json.loads(go("score", k, input=json.dumps(R)))]
