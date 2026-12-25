"""main_next2.patch against main_next.patch on 20 open development sets (10 family, 5 nearly linear, 5 laws): both results of fit, no deadline, 3 GB.  Pass, fixed before the run: noise model, output, trees, constants, log posterior, evidence and number of scored states equal to the last digit in all 40 pairs.
usage: OLD=dir NEW=dir MILD=dir GA=dir SYN=dir python check_main_next2.py run OUT.jsonl | report OUT.jsonl"""
import os, sys, json, subprocess
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
S = dict(family=range(810_000, 810_010), near=range(764_048, 764_053), laws=5); Q = ("noise", "top", "trees", "lp", "logZ", "mass", "v", "n_scored")
def one(arm, b, s):
    c = os.path.abspath(os.environ[arm]); sys.path[0] = c; sys.path.insert(1, c); import infer, model, bench_unified as U; sys.path.insert(1, os.environ["MILD"]); import opt_run as R; s = int(s)
    D = R.law(s) if b == "laws" else R.near(s) if b == "near" else __import__("family").draw(s); assert all(m.__file__.startswith(c + "/") for m in (infer, model, U))
    for i, r in enumerate(U.fit(D["X"], D["y"], "normal", seed=s, max_gb=3)):
        st = r["st"]; print(json.dumps(dict(arm=arm, block=b, seed=s, result=i, noise=r["noise"], top=st.top, trees=repr(st.trees), lp=float(st.lp), logZ=r["logZ"], mass=r["mass"], v=[float(x) for x in st.v], n_scored=r["n_scored"], lead=r["dense"][1] if "dense" in r else None, say=r.get("say"), secs=round(r["secs"], 1))))
def run(out):
    from multiprocessing.pool import ThreadPool; sys.path.insert(1, os.environ["MILD"]); import opt_run as R; T = [(a, b, s) for b, q in S.items() for s in (R.block("laws")[:q] if b == "laws" else q) for a in ("OLD", "NEW")]; assert not os.path.exists(out)
    def go(j): p = subprocess.run([sys.executable, __file__, "one", *map(str, j)], capture_output=True, text=True); assert p.returncode == 0, (j, p.stderr[-1500:]); return "".join(l + "\n" for l in p.stdout.splitlines()[-2:])
    with ThreadPool(4) as P, open(out, "a") as f:
        for l in P.imap_unordered(go, T): f.write(l); f.flush()
def report(out):
    R = {(r["arm"], r["block"], r["seed"], r["result"]): r for r in map(json.loads, open(out))}; P = [(r, R["NEW", *k[1:]]) for k, r in R.items() if k[0] == "OLD"]; assert len(R) == 80 and len(P) == 40; bad = [(x["block"], x["seed"]) for x, y in P if any(x[q] != y[q] for q in Q)]
    N = [y for _, y in P if y["result"]]; assert all(y["say"] and y["lead"] is not None for y in N); print(len(P), "pairs, not equal:", bad, "| many small effects lead on", sum(y["lead"] > 0 for y in N), "of", len(N), "| seconds", round(sum(x["secs"] for x, _ in P)), round(sum(y["secs"] for _, y in P)), "FAIL" if bad else "PASS"); assert not bad
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
