"""Independent check of the frozen test on branch synthesis (seeds 770,000-773,019).  Step 1, in a checkout of synthesis: frozen_check.py data OUT.  Step 2, in the run directory of audit_cells: frozen_check.py grade OUT -> results/audit_frozen.jsonl.
Every stored structure ("key") is refitted here on the noisy training data; errors and the strict grade come from that refit, not from the row."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, subprocess, inspect, multiprocessing, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); SEEDS = [770000 + o + i for o, n in ((0, 60), (1000, 60), (2000, 60), (3000, 20)) for i in range(n)]
def rows(): R = [json.loads(l) for k in range(4) for l in subprocess.run(["git", "-C", ROOT, "show", f"origin/synthesis:results/synth_frozen_{k}.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()]; assert len(R) == 400 == len({(r["seed"], r["arm"]) for r in R}) and {r["seed"] for r in R} == set(SEEDS); return R
def data(out):
    sys.path.insert(0, os.getcwd()); import bench_synth as B, bench_rand as BR; got = {}
    def finish(rng, f, X, *a): got["F"] = f(X); return old(rng, f, X, *a)
    old, B.finish = B.finish, finish; src = inspect.getsource(BR.draw).replace("return dict(X=X,", "return dict(f_train=f, X=X,"); assert "f_train" in src; exec(src, vars(BR))
    for s in SEEDS: D = B.data(s); F = D["f_train"] if "f_train" in D else got.pop("F"); np.savez(f"{out}/{s}.npz", X=D["X"], y=D["y"], F=F, Xt=D["Xt"], ft=D["ft"], Xe=D["Xe"], fe=D["fe"], truth=D["truth"])
def one(a):
    r, out = a; import audit_cells as A, sympy as sp; D = np.load(f"{out}/{r['seed']}.npz"); q = {k: r[k] for k in ("seed", "arm", "group", "right", "mse_in", "mse_ex", "mae_in", "mae_ex", "secs", "F")} | dict(status=r["status"][:6], cut=len(r["key"]) == 400, strict=False, my_in=1., my_ex=1., my_ain=1., my_aex=1.)
    if r["status"] != "ok" or q["cut"]: return q
    X, y = D["X"], D["y"]; assert str(D["truth"]) == r["truth"]; xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), D["Xt"].min()) > 0 else {"real": True}))
    e = sp.sympify(A.v2_expr(r["key"], X, y, r["rule_noise"]) if r["key"] else str(float(np.median(y))), locals={str(v): v for v in xs}); g = sp.lambdify(xs, e, ["numpy", "scipy"]); med = np.median(y)
    for n, Z, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
        k = np.isfinite(f); p = np.broadcast_to(np.asarray(g(*Z.T), float), len(Z))[k] - f[k]; m = med - f[k]
        if np.isfinite(p).all(): q |= {"my_" + n: min(1., float((p ** 2).mean() / (m ** 2).mean())), "my_a" + n: min(1., float(abs(p).mean() / abs(m).mean()))}
    if e.free_symbols and not e.has(sp.zoo, sp.nan, sp.I): e = A.dust(e, xs, D["Xt"]); j = A.judge(e, xs, X, y, D["F"], D["Xt"], D["ft"]); q["strict"] = bool(j["match"] and not j["junk"] and j["near"])
    return q
def grade(out):
    sys.path.insert(0, H); f = f"{ROOT}/results/audit_frozen.jsonl"; done = {(r["seed"], r["arm"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    with multiprocessing.Pool(4) as P, open(f, "a") as o:
        for q in P.imap_unordered(one, [(r, out) for r in rows() if (r["seed"], r["arm"]) not in done]): print(json.dumps(q), file=o, flush=True)
if __name__ == "__main__": dict(data=data, grade=grade)[sys.argv[1]](sys.argv[2])
