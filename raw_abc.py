"""The 45 raw sets of three VaSST laws with three versions on one host: set by set, A, B and C at the same moment, one thread each, same budget and seed.  Ungraded.
python raw_abc.py CODE_A CODE_BC OUT.jsonl LAW ..   GA, MILD (vasst_data.py), HOST_CODE = checkout for the host factor; resumes at the next set.
A = a331ec8; B = main-next, w = 1/2; C = main-next, w = W0 (.1154, the old share).  Every row keeps the noise models' best scores, counts and structures, for a look at the cause without the truth."""
import os, sys, json, subprocess, time; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
from multiprocessing.pool import ThreadPool
HASH = dict(A="08a86c6668f72a2f", B="f71fdb413fa4c58b", C="f71fdb413fa4c58b")
def one(arm, code, k):
    import hashlib; sys.path[:0] = [os.environ["MILD"]]; import vasst_data as V; D = V.draw("paper", k); sys.path[:0] = [code]; import infer, model, bench_unified as U, decide as E
    assert all(m.__file__.startswith(code + "/") for m in (infer, model, U)) and hashlib.sha256(b"".join(open(f"{code}/{f}.py", "rb").read() for f in ("infer", "model"))).hexdigest()[:16] == HASH[arm]
    kw = {} if arm == "A" else dict(w=dict(B=.5, C=model.W0)[arm]); t = time.time(); g, r = U.fit(D["X"], D["y"], "normal", budget=200., seed=0, max_gb=8, **kw); st = r["st"]; assert arm == "A" or r["m"].w == kw["w"]
    q = lambda r: dict(noise=r["noise"], secs=round(r["secs"], 1), lp=float(r["st"].lp), logZ=r["logZ"], n_scored=r["n_scored"], expanded=r["expanded"], sweeps=r["sweeps"])
    return dict(block="paper", key=k, method="ours", arm=arm, secs=round(r["secs"], 1), wall=round(time.time() - t, 1), expr=E.eq(st, D["X"].shape[1], D["X"]), picked=q(r), normal=q(g), top=bool(st.top), trees=repr(st.trees), v=st.v.tolist())
def host():
    f = lambda _: (time.time(), subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=os.environ["HOST_CODE"], check=True, capture_output=True), time.time())
    with ThreadPool(4) as P: s = sorted(b - a for a, _, b in P.map(f, range(4), chunksize=1))
    return round((s[1] + s[2]) / 2 / 20.3, 3)
def run(A, B, out, *laws):
    go = lambda a: subprocess.run([sys.executable, os.path.abspath(__file__), "one", a, A if a == "A" else B, k], check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()[-1]
    H = lambda law, when: print(json.dumps(dict(law=law, when=when, F=host(), at=time.strftime("%H:%M", time.gmtime()))), file=open(out + ".host", "a"), flush=True)
    for law in laws:
        H(law, "before")
        for k in [f"{law}/{sd}/{r}" for sd in (0., .1, .2) for r in range(5)]:
            n = sum(json.loads(l)["key"] == k for l in open(out)) if os.path.exists(out) else 0; assert n in (0, 3), (k, n)
            if n == 0:
                with ThreadPool(3) as P: L = P.map(go, "ABC", chunksize=1)
                open(out, "a").write("".join(l + "\n" for l in L))
        H(law, "after")
if __name__ == "__main__": print(json.dumps(one(*sys.argv[2:]), default=lambda o: o.item())) if sys.argv[1] == "one" else run(*sys.argv[1:])
