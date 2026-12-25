"""main-next against the patched code it was made from, on 40 open development sets: family 810,000-810,019, nearly linear laws 764,048-764,057, the first 10 laws without sin / cos of the 850,000 block.  No deadline, so the steps do not depend on the clock.
half: a331ec8 + combined.patch + prior_w.patch (infer + model 5e8678d607530715) with THETA 0,.5,1,1   against   this version, default w
own:  a331ec8 + combined.patch (infer cab4aa5ecc41b9ca, model afae3c7d00f2d774)                        against   this version, w = W0 (.1154)
Pass, fixed before the run: in all 80 pairs the same noise model, output, trees and reported trees; |difference| of log posterior and of logZ at most 1e-9.  Constants (relative difference) and number of scored states are printed beside it.
GB = memory the deep move may plan for: 8 for the first 11 sets, then a set ended by lack of memory (4 fits of up to 8 GB on a 15 GB host); 3 for the other 29.  Always the same in all four arms of a set.
usage: REF=dir COMB=dir MILD=dir GA=dir SYN=dir python check_main_next.py run OUT.jsonl | report OUT.jsonl      (MILD, GA, SYN: checkouts of mild-symbolic, grid-audit, synthesis for the data)"""
import os, sys, json, subprocess
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
GB = int(os.environ.get("GB", 3)); HERE = os.path.dirname(os.path.abspath(__file__)); ARMS = dict(half=("REF", None), half_next=(HERE, None), own=("COMB", None), own_next=(HERE, "W0"))
def draw(b, s):
    sys.path.insert(1, os.environ["MILD"]); import opt_run as R; return R.law(s) if b == "laws" else R.near(s) if b == "near" else __import__("family").draw(s)
def one(arm, b, s):
    c, w = ARMS[arm]; c = os.path.abspath(os.environ.get(c, c)); sys.path[0] = c; import infer, model, bench_unified as U; D = draw(b, int(s)); assert all(m.__file__.startswith(c + "/") for m in (infer, model, U))
    r = U.fit(D["X"], D["y"], "normal", seed=int(s), max_gb=GB, **(dict(w=getattr(model, w)) if w else {}))[1]; st = r["st"]
    print(json.dumps(dict(arm=arm, block=b, seed=int(s), noise=r["noise"], top=st.top, trees=repr(st.trees), lp=float(st.lp), logZ=r["logZ"], v=[float(x) for x in st.v], n_scored=r["n_scored"], max_gb=GB, secs=round(r["secs"], 1))))
def run(out):
    from multiprocessing.pool import ThreadPool; sys.path.insert(1, os.environ["MILD"]); import opt_run as R
    done = {(r["arm"], r["block"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); T = [(a, b, s) for b, S in dict(family=range(810_000, 810_020), near=range(764_048, 764_058), laws=R.block("laws")[:10]).items() for s in S for a in ARMS if (a, b, s) not in done]
    def go(j): p = subprocess.run([sys.executable, __file__, "one", *map(str, j)], capture_output=True, text=True, env=os.environ | dict(THETA="[0, 0.5, 1, 1]")); assert p.returncode == 0, (j, p.stderr[-1500:]); return p.stdout.splitlines()[-1]
    with ThreadPool(4) as P, open(out, "a") as f:
        for l in P.imap_unordered(go, T): f.write(l + "\n"); f.flush()
def report(out):
    R = {(r["arm"], r["block"], r["seed"]): r for r in map(json.loads, open(out))}; assert len(R) == 160; bad = 0
    for a in ("half", "own"):
        P = [(r, R[a + "_next", *k[1:]]) for k, r in R.items() if k[0] == a]; same = [all(x[q] == y[q] for q in ("noise", "top", "trees")) for x, y in P]; d = lambda q: max(abs(x[q] - y[q]) for x, y in P); dv = max(abs(p - q) / max(abs(p), 1e-12) for (x, y), s in zip(P, same) if s for p, q in zip(x["v"], y["v"])); ok = all(same) and d("lp") <= 1e-9 and d("logZ") <= 1e-9; bad += not ok
        print(a, len(P), "pairs, same equation", sum(same), "| largest difference: lp", d("lp"), "logZ", d("logZ"), "constants", dv, "| same number of scored states", sum(x["n_scored"] == y["n_scored"] for x, y in P), "| seconds", round(sum(x["secs"] for x, _ in P)), round(sum(y["secs"] for _, y in P)), "PASS" if ok else "FAIL")
        [print("  differs:", x["block"], x["seed"], x["trees"], y["trees"], x["lp"], y["lp"]) for (x, y), s in zip(P, same) if not s or abs(x["lp"] - y["lp"]) > 1e-9]
    assert not bad
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
