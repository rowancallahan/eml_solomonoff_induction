"""BMS at 600 reference-host seconds per fit, no memory cap, on the 102 random draws; adapter and strict rule of rand_base.py, budget / host convention of rand600.py (branch random-600).
usage: BMS_DIR=.. CAL_DIR=<worktree of rand-bench-2> python grid_bms600.py   (4 fits in parallel, resumable, commits and pushes after every batch) -> results/grid_bms_random600.jsonl
host_factor = median wall of 4 parallel `rand_like.py fair_term 109` / 20.3, redone between batches when an hour old and after every start.  secs = secs_raw / factor.
expr is in full precision and has fac(z) = gamma(z + 1) already (fac_fixed).  mae_in / mae_ex, in_ / ex: as grid_mae.py (returned model, no refit; Xt / Xe; relative to predicting median y, 1 if non-finite)."""
import os, sys, json, time, subprocess, numpy as np
import grid_bms as GB  # sets threads, imports rand_base
import rand_base as R, sympy as sp, scipy.special
from multiprocessing.pool import ThreadPool
FAMS, OUT, HOST = ("lin_odd", "mult_log", "law", "sparse_lin", "periodic", "rational"), "results/grid_bms_random600.jsonl", "results/grid_host_grid-bms-c.jsonl"

def one(case, seed, F):  # child: a "FIT " line as soon as the model exists (kept if scoring dies), then a "ROW " line
    import pandas; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; import bms  # before the clock
    D = GB.data("random", case, seed, None); assert seed < 900_000; np.seterr(all="ignore"); R.BUDGET = round(600 * F)
    t = time.time(); e, = R.bms(D["X"], D["y"], seed); raw = time.time() - t; fit = dict(secs=round(raw / F, 1), secs_raw=round(raw, 1), expr=sp.sstr(e, full_prec=True), **R.bms.raw); print("FIT " + json.dumps(fit), flush=True)
    f = sp.lambdify(R.SYM(D["X"].shape[1]), e, [{"gamma": scipy.special.gamma}, "numpy"]); mae = {}
    for k, X, y in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
        m = np.abs(np.broadcast_to(np.asarray(f(*X.T), float), y.shape) - y).mean(); ok = bool(np.isfinite(m)); mae |= {f"mae_{k}": float(m) if ok else None, "in_" if k == "in" else "ex": float(m / np.abs(y - np.median(D["y"])).mean()) if ok else 1.}
    strict, maxerr, n = R.score(e, D)
    print("ROW " + json.dumps(dict(fit, exact=bool(strict and n <= R.nroots(D)), maxerr=maxerr, n_terms=n, status="ok" if e.free_symbols else "empty", truth=D["truth"], **mae)))

def job(a):
    case, seed, fam, F = a; B = round(600 * F); limit = B + 900; t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(limit), sys.executable, __file__, "one", case, str(seed), str(F)], capture_output=True, text=True); wall = time.time() - t
    L = {l[:3]: json.loads(l[4:]) for l in p.stdout.splitlines() if l[:4] in ("FIT ", "ROW ")}
    if p.returncode: status = "timeout" if wall >= limit else "oom" if p.returncode in (-9, 137) else "crash"; print(case, seed, p.returncode, status, p.stderr[-2000:], file=sys.stderr, flush=True)
    out = L["ROW"] if not p.returncode else dict(dict(secs=round(wall / F, 1), secs_raw=round(wall, 1), expr="", exact=False, maxerr=None), **L.get("FIT", {}), status=status)
    return dict(suite="random", case=case, seed=seed, fam=fam, method="bms", budget=600, budget_raw=B, host_factor=round(F, 3), fac_fixed=True, **out)

def calibrate(P):
    def one_(_):
        t = time.time(); subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=os.environ["CAL_DIR"], capture_output=True, check=True); return time.time() - t
    s = P.map(one_, range(4), chunksize=1); F = float(np.median(s)) / 20.3; n = sum(1 for _ in open(OUT)) if os.path.exists(OUT) else 0
    with open(HOST, "a") as f: f.write(json.dumps(dict(utc=time.strftime("%FT%TZ", time.gmtime()), host_factor=round(F, 3), seconds=[round(x, 1) for x in s], reference=20.3, load="4 parallel calibrations", covers=f"grid_bms_random600 rows from line {n + 1} to the next entry")) + "\n")
    print("host factor", F, flush=True); return F

def push(msg):
    subprocess.run(["git", "add", OUT, HOST], check=True)
    subprocess.run(["git", "commit", "-qm", msg + "\n\nCo-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01MfKuVc4z66TLUQ3nhKoxV9"], check=True)
    for i in range(4):
        if subprocess.run(["git", "push", "-q", "origin", "grid-bms-c"]).returncode == 0: return
        time.sleep(2 ** (i + 1))
    assert False, "push failed"

def main():
    S = [(c, s) for c, s, _ in GB.cases("random")]; fam = {d: GB.data("random", *d, None)["meta"]["fam"] for d in S}; assert sorted(fam.values()) == sorted(FAMS * 17)
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    jobs = [(*d, f) for f in FAMS for d in S if fam[d] == f and d not in done]; last = 0
    with ThreadPool(4) as P:
        while jobs:
            if time.time() - last > 3600: F, last = calibrate(P), time.time()
            for r in P.imap_unordered(job, [(*j, F) for j in jobs[:4]]):
                with open(OUT, "a") as f: f.write(json.dumps(r) + "\n")
                print(time.strftime("%H:%M"), r["fam"], r["seed"], r["exact"], r["secs"], r["status"], flush=True)
            jobs = jobs[4:]; push(f"grid: BMS 600 s on random, {102 - len(jobs)} of 102")

if __name__ == "__main__":
    if sys.argv[1:]: one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    else: main()
