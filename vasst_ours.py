"""Our arm of the comparison with VaSST, one process and one thread per fit, default settings.   python vasst_ours.py CODE OUT.jsonl    GA, NP = 3; resumes.   Rows are ungraded: python vasst_ours.py grade ROWS.jsonl .. > GRADED.jsonl"""
import os, sys, json, subprocess; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import vasst_data as V
def one(code, b, s):
    sys.path[:0] = [code]; import infer, bench_unified as U, decide as E; assert infer.__file__.startswith(code) and U.__file__.startswith(code); k = s if b in ("paper", "grouped") else int(s); D = V.draw(b, k); r = U.fit(D["X"], D["y"], "normal", budget=200., seed=0, max_gb=8)[1]
    return dict(block=b, key=k, method="ours", secs=round(r["secs"], 1), expr=E.eq(r["st"], D["X"].shape[1], D["X"]))
def run(code, out):
    from multiprocessing.pool import ThreadPool; done = {(r["block"], r["key"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); T = [j for j in V.sets() if j not in done]; print(len(T), "fits", flush=True)
    def go(j): p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", os.path.abspath(code), j[0], str(j[1])], capture_output=True, text=True); assert p.returncode == 0, (j, p.stderr[-1500:]); return p.stdout.splitlines()[-1]
    with ThreadPool(int(os.environ.get("NP", 3))) as P, open(out, "a") as f:
        for o in P.imap_unordered(go, T): f.write(o + "\n"); f.flush()
def g(r): return r | V.grade(r["block"], r["key"], r["expr"])
if __name__ == "__main__":
    if sys.argv[1] == "one": print(json.dumps(one(*sys.argv[2:])))
    elif sys.argv[1] == "grade":
        from multiprocessing import Pool; R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
        with Pool(3) as P: [print(json.dumps(r, default=float)) for r in P.imap(g, R)]
    else: run(*sys.argv[1:])
