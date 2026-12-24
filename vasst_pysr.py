"""PySR on VaSST's own equations: the 90 raw ("paper") and 60 grouped sets of mild-symbolic's vasst_data.py, exactly as in the sine test (audit/sine_drive.py at 66cb901f, called unchanged): 120 reference seconds, 4 slots, 1 thread, 8 GB, pinned environment, a drift over 20% repeats the shard.  Ungraded.
Operators + - * /, exp log sqrt square sin cos; maxsize 30.   MILD= GA=   python vasst_pysr.py data DIR | run DIR K/N | export DIR OUT.jsonl"""
import os, sys, json, hashlib, glob; os.environ["PART"] = "pysr"; AUD = os.environ.get("AUD", "/tmp/newlaw/aud_66cb901f"); c, d, *a = sys.argv[1:]; d = os.path.abspath(d); KEYS = 90, 60
SET = dict(binary=["+", "-", "*", "/"], unary=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, budget_ref_s=120, select="best", pysr="2.7.3")
def sets(): sys.path[:0] = [os.environ["MILD"]]; import vasst_data as V; J = [("paper", k) for k in V.PAPER] + [("grouped", k) for k in V.PAPER if k.split("/")[0] in V.GROUPS]; assert (len(J), len(V.PAPER)) == (sum(KEYS), KEYS[0]); return J, V
if c == "data":
    import numpy as np; J, V = sets(); sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest(); D = {i: V.draw(*j) for i, j in enumerate(J)}; f = f"{d}/vasst.npz"; assert not os.path.exists(f) and all(len(q["y"]) == 1800 for q in D.values())
    np.savez(f, **{f"{i}_{z}": q[z] for i, q in D.items() for z in "Xy"}); json.dump(dict(sets={i: sha(q["X"], q["y"]) for i, q in D.items()}, file=hashlib.sha256(open(f, "rb").read()).hexdigest()), open(f"{d}/vasst_sha256.json", "w"))
elif c == "run": sys.path[:0] = [AUD + "/audit"]; import sine_drive as S; S.BLOCKS["vasst"] = range(sum(KEYS)); S.run(f"{d}/vasst.npz", a[0], f"{d}/pysr_{a[0].split('/')[0]}.jsonl")
else:  # two rows per set: PySR's own pick and the length pick (pysr_pick.py: N log mse + complexity log N)
    J, V = sets(); sys.path[:0] = [AUD]; import pysr_pick; R = [json.loads(l) for f in sorted(glob.glob(f"{d}/pysr_*.jsonl")) for l in open(f)]; assert sorted(r["seed"] for r in R) == list(range(sum(KEYS))); O = []
    for r in sorted(R, key=lambda r: r["seed"]):
        b, k = J[r["seed"]]; q = dict(block=b, key=k, status=r["status"], secs=r["secs"], secs_raw=round(r["secs_raw"], 1), host_factor=r["host_factor"], host_factor_after=r["host_factor_after"], seed=r["seed"], settings=SET)
        if r["status"] != "ok": O += [q | dict(method="pysr", pick=p, expr=None) for p in ("best", "length")]; continue
        D = V.draw(b, k); i = pysr_pick.pick(D["X"], D["y"], r["front"]); O += [q | dict(method="pysr", pick="best", expr=r["expr"], front=r["front"]), q | dict(method="pysr", pick="length", expr=r["front"][i]["expr"])]
    open(a[0], "w").write("".join(json.dumps(o) + "\n" for o in O)); print(len(O), "rows", sum(r["status"] != "ok" for r in R), "failures")
