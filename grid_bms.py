"""BMS cells of the baseline grid, through the existing adapters (baselines_fm.job_classic / job_lin, bl_grid.job).
usage: BMS_DIR=... python grid_bms.py {truth | run SUITE [N] | one SUITE CASE SEED}
Fit budget (checked between MCMC sweeps) and hard kill (status timeout): limits(suite), scaled by the host factor.
Poisson: BMS has only a Gaussian likelihood (no Poisson). Rows: results/grid_bms_SUITE.jsonl, resumable."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np, sympy as sp, scipy.optimize
from concurrent.futures import ThreadPoolExecutor
import baselines_fm as F, bench_classic as BC, bench_linreg as L
FACTOR = 1.75  # this host: results/grid_host_grid-bms-a.jsonl; classic and poisson budgets are 120 s x FACTOR (linreg rows: 120 s, all out of memory)
limits = lambda suite: (120, 180) if suite == "linreg" else (round(120 * FACTOR), round(180 * FACTOR))  # fit budget, hard kill
assert os.path.isfile(F.BMS_DIR + "/bms.py") and F.LIN_BUDGET == 120

def keys(suite):  # classic: all 240; linreg: the cells without existing BMS rows
    if suite == "classic": return [(f"{n}|{l}", s) for s in range(3) for l in BC.LVL for n in BC.T]
    if suite == "linreg": return [(g, s) for g in L.REGIMES if L.REGIMES[g]["p"] >= 1000 for s in range(5)]
    import bl_grid; return bl_grid.keys(suite)  # poisson, odd, autofe, wide

def one(suite, case, seed):  # child: one fit + exact check -> one JSON line
    got = {}; budget = limits(suite)[0]; sys.path[:0] = [F.BMS_DIR, F.BMS_DIR + "/Prior"]; import bms; sample = bms.BMS.sample
    def sample2(self, *a, **k):  # the adapters hard-code max_time=120
        assert k["max_time"] == 120; t = time.monotonic(); r = sample(self, *a, **k | dict(max_time=budget)); got["raw"] = self.mdl_model.pr(show_pow=True); assert time.monotonic() - t >= budget; return r
    bms.BMS.sample = sample2
    def keep(f):  # remember the adapter's (expr, predict)
        def g(*a, **k): got["e"], h = f(*a, **k); return got["e"], h
        return g
    if suite == "classic":
        name, lvl = case.rsplit("|", 1); close = BC.close
        def close2(mu, fg, *a): got["maxerr"] = float(np.abs(mu - fg).max() / np.abs(fg).max()); return close(mu, fg, *a)
        BC.close, F.METH["bms"] = close2, keep(F.m_bms)
        r = json.loads(F.job_classic(("bms", name, float(lvl), seed))); out = dict(exact=r["recovered"], secs=r["secs"])
    elif suite == "linreg":
        coef = F.lin_coef
        def coef2(e, p): got["e"] = e; return coef(e, p)
        F.lin_coef = coef2; r = json.loads(F.job_lin(("bms", case, seed)))
        got["maxerr"] = r["max_err"]; out = dict(exact=r["tp"] == r["k"] and r["fp"] == 0 and r["missed"] == 0, secs=r["secs"], **{k: r[k] for k in ("tp", "fp", "missed", "interaction", "r2_test")})
    else:
        import bl_grid as G; ls = G.least_squares
        def ls2(f, z, **k): s = ls(f, z, **k); got["res"] = s.fun; return s
        G.least_squares, G.m_bms = ls2, keep(G.m_bms); r = G.job(suite, case, seed, "bms"); out = dict(exact=bool(r["exact"]), secs=r["secs"], **{k: r[k] for k in ("r2", "r2_ext") if k in r})
        if "res" in got: got["maxerr"] = float(np.abs(got["res"]).max() / np.abs(G.data(suite, case, seed)[3]).max())
    e = got["e"]; print(json.dumps(out | dict(maxerr=got.get("maxerr"), expr=str(e), raw=got["raw"], status="ok" if e.free_symbols else "empty")))

def job(suite, case, seed):
    budget, HARD = limits(suite); t = time.time(); c = subprocess.run(["timeout", "-s", "KILL", str(HARD), sys.executable, __file__, "one", suite, case, str(seed)], capture_output=True, text=True); secs = time.time() - t
    if c.returncode == 0: r = json.loads(c.stdout.strip().splitlines()[-1])
    else: r = dict(exact=False, secs=secs, maxerr=None, expr="", status="timeout" if secs >= HARD else "oom" if c.returncode == -9 else "crash", err=f"rc={c.returncode} " + c.stderr[-500:])
    return dict(suite=suite, case=case, seed=seed, method="bms", budget=budget) | r

def run(suite, n=None):  # linreg: 1 process, a p = 1000 fit needs more than 13 of the 15 GB
    out = f"results/grid_bms_{suite}.jsonl"; done = {(r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [j for j in keys(suite) if j not in done][:n and int(n)]
    raw = f"results/grid_bms_{suite}_raw120.jsonl"; old = {(r["case"], r["seed"]) for r in map(json.loads, open(raw))} if os.path.exists(raw) else set()
    jobs.sort(key=lambda j: j in old)  # never-run cells first, then the redo of the 120 s rows
    with ThreadPoolExecutor(1 if suite == "linreg" else 4) as ex, open(out, "a") as f:
        for r in ex.map(lambda j: job(suite, *j), jobs): f.write(json.dumps(r) + "\n"); f.flush(); print(r["case"], r["seed"], r["status"], r["exact"], round(r["secs"]), flush=True)

def truth():  # the true formula must pass each suite's check, a perturbed one must not
    import bl_grid as G
    x = F.SYM(3); name = "gravity G m1 m2/r^2"; _, _, Xg, fg = BC.data(name, .05, 1); e = sp.Float(6.6) * x[0] * x[1] / x[2] ** 2
    assert F.consts_err(e, x, Xg, fg)[0] and not F.consts_err(e + x[0], x, Xg, fg)[0]
    _, _, Xc, fc, _, _, tol, _ = G.data("poisson", "exp2|100", 0); e = sp.exp(sp.Float(.31) + sp.Float(.59) * x[0] - sp.Float(.52) * x[1])
    assert G.exact(e, Xc, fc, tol) and not G.exact(e + x[2], Xc, fc, tol)
    for suite, case, e in [("odd", "x1/x2+x3", lambda x: sp.Float(1.01) * x[0] / x[1] + x[2]), ("autofe", "lin+x3/x4", lambda x: 1 + sp.Float(2.01) * x[0] - sp.Float(1.49) * x[1] + x[2] + 2 * x[2] / x[3]),
                           ("wide", "x*y|rel", lambda x: sp.Float(1.01) * x[0] * x[1])]:
        _, _, Xc, fc, _, _, tol, _ = G.data(suite, case, 0); xs = F.SYM(Xc.shape[1])
        assert G.exact(e(xs), Xc, fc, tol) and not G.exact(e(xs) + xs[0] * xs[0], Xc, fc, tol), suite
    *_, beta, gamma = L.sim(seed=0, **L.REGIMES["p1000_n50_int"]); xs = F.SYM(1000)
    e = 1 + sum(beta[j] * xs[j] for j in np.flatnonzero(beta)) + gamma[2] * xs[gamma[0]] * xs[gamma[1]]
    bh, gh, nl = F.lin_coef(e, 1000); r = L.score(beta, bh, gamma, gh); assert r["tp"] == r["k"] and r["fp"] == nl == 0 and r["interaction"]
    print("truth ok")

if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "one": one(a[0], a[1], int(a[2]))
    else: dict(run=run, truth=truth)[c](*a)
