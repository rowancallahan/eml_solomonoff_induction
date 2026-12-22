"""Operon on the core_poly sets 720,108..720,215: core_poly's data, score, exact check and row, method `operon` added. usage: python core_operon.py  (resumable) -> results/core_poly_operon.jsonl
Fit as rand_base.operon (sin/cos), 120 reference s x host factor, one thread, 4 in parallel; pick = operon_pick.py's MDL pick; constants %.17g (Operon printed with 45 decimals: exact float32).
Host factor: `rand_like.py fair_term 109` (code 7f6ec0d, in CAL_DIR) 4 in parallel / 20.3, before the run and every 30 min with the pool drained; a window uses the median of all readings so far."""
import os, sys, re, json, time, subprocess, types, numpy as np
import core_poly as C
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
g17 = lambda s: re.sub(r"-?\d+\.\d+", lambda m: "%.17g" % float(m[0]), s)
def operon(D, B):
    from pyoperon.sklearn import SymbolicRegressor; import operon_pick as OP, sympy as sp
    X, y = D["X"], D["y"]; t = time.time()
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=round(B), n_threads=1, random_state=D["meta"]["seed"]).fit(X, y); secs = time.time() - t
    F = o.pareto_front_; p = OP.pick(X, y, F); assert p["lost"] == 0; xs = C.symbols(X); S = lambda m: g17(o.get_model_string(m["tree"], 45))
    front = [dict(expr=S(m), length=int(m["length"]), mse=float(m["mean_squared_error"]), mdl=v) for m, v in zip(F, p["mdls"])]; i = p["mdl"]
    e = sp.sympify(front[i]["expr"], locals={f"X{j + 1}": x for j, x in enumerate(xs)}); f = C.lam(e, xs); own = {}
    for k, Z, z in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):  # Operon's own float32 predictions, same measures
        q = np.asarray(o.evaluate_model(F[i]["tree"], Z), float); med = np.median(y)
        for n, v in (("mae", np.abs(q - z).mean() / np.abs(med - z).mean()), ("mse", ((q - z) ** 2).mean() / ((med - z) ** 2).mean())): own[f"{n}_{k}_model"] = float(v) if np.isfinite(v) else 1.
    return f, e, dict(secs=secs, equation=front[i]["expr"], length=front[i]["length"], sd=p["sd"], pick=i, front=front, **own)
C.operon = operon
if sys.argv[1:2] == ["one"]: C.one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4])); sys.exit()
C.subprocess = types.SimpleNamespace(run=lambda a, **k: subprocess.run([("core_operon.py" if x == "core_poly.py" else x) for x in a], **k))
CAL, OUT, LOG = os.environ["CAL_DIR"], "results/core_poly_operon.jsonl", "results/core_poly_operon_cal.jsonl"
def cal1(_):
    t = time.time(); p = subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=CAL, capture_output=True, text=True); d = time.time() - t
    r = json.loads(p.stdout); assert r["key"] == "exp: sq(ln(x1)) + x1" and r["lp"] == 502.19, r; return d
def cal(P):
    ts = list(P.map(cal1, range(4))); all_ = [t for l in open(LOG) for t in json.loads(l)["secs"]] if os.path.exists(LOG) else []
    F = round(float(np.median(all_ + ts)) / 20.3, 3); open(LOG, "a").write(json.dumps(dict(time=time.strftime("%F %T"), secs=[round(t, 2) for t in ts], this=round(float(np.median(ts)) / 20.3, 3), used=F)) + "\n"); print("host factor", F, ts, flush=True); return F
done = {json.loads(l)["seed"] for l in open(OUT)} if os.path.exists(OUT) else set(); todo = [s for s in range(720108, 720216) if s not in done]
with ThreadPoolExecutor(4) as P:
    while todo:
        F = cal(P); t0 = time.time(); run = set()
        while run or (todo and time.time() - t0 < 1800):
            while todo and len(run) < 4 and time.time() - t0 < 1800: run.add(P.submit(C.job, ("operon", todo.pop(0), F)))
            fin, run = wait(run, return_when=FIRST_COMPLETED)
            for r in (x.result() for x in fin):
                open(OUT, "a").write(json.dumps(r) + "\n"); print(r["seed"], r["form"], r["status"][:100], r["exact"], r["mse_in"], r["secs_raw"], flush=True)
                assert not r["status"].startswith("crash"), r["status"]
    cal(P)
print("DONE", flush=True)
