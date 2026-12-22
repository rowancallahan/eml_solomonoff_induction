"""BMS on linreg (bench_linreg.REGIMES, 12 regimes x 5 seeds = 60) with baselines_fm.lin_bms / job_lin unchanged except the budget: 120 reference s x host factor
(results/grid_host_bl-grid.jsonl); p = 1000 included (fm_linreg skipped it). Full equation stored (expr, sympy; bms_raw: BMS string + parameter values, repr).
usage: BMS_DIR=... python bms_linreg.py run   (4 processes, resumable) -> results/grid_bms_linreg120.jsonl;  python bms_linreg.py one REGIME SEED (child, hard cap BUDGET + 600 s)"""
import os, sys, json, time, subprocess
from multiprocessing.pool import ThreadPool
F = json.loads(open("results/grid_host_bl-grid.jsonl").read())["factor"]; BUDGET = round(120 * F); os.environ["LIN_BUDGET"] = str(BUDGET); OUT = "results/grid_bms_linreg120.jsonl"

def one(reg, seed):
    import baselines_fm as B
    lb, cap = B.lin_bms, {}
    def lin_bms(X, y, s):  # B.lin_bms, plus the raw BMS model kept for the row
        import bms; orig = bms.BMS.sample
        def sample(self, *a, **k): r = orig(self, *a, **k); cap["raw"] = self.mdl_model.pr(show_pow=True); cap["par"] = {q: {n: repr(float(v)) for n, v in d.items()} for q, d in self.mdl_model.par_values.items()}; return r
        bms.BMS.sample = sample; e = lb(X, y, s); cap["expr"] = str(e); return e
    sys.path[:0] = [B.BMS_DIR, B.BMS_DIR + "/Prior"]; B.lin_bms = lin_bms
    print(json.dumps(json.loads(B.job_lin(("bms", reg, seed))) | dict(host_factor=F, expr=cap["expr"], bms_raw=dict(raw=cap["raw"], par_values=cap["par"]))))

def go(a):
    reg, seed = a; t = time.time(); p = subprocess.run(["timeout", str(BUDGET + 600), sys.executable, "bms_linreg.py", "one", reg, str(seed)], capture_output=True, text=True)
    r = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(regime=reg, seed=seed, method="bms", budget=BUDGET, host_factor=F, secs=round(time.time() - t, 1),
                                                                            status="timeout" if p.returncode == 124 else "crash", err=p.stderr[-300:])
    return r | dict(secs_ref=round(r["secs"] / F, 1), status=r.get("status", "ok"))

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3])); sys.exit()
    import bench_linreg as L; os.environ.setdefault("BMS_DIR", "/tmp/claude-0/s/641783059367/scratchpad/ext/bms_orig"); assert os.path.isdir(os.environ["BMS_DIR"])
    done = {(r["regime"], r["seed"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(OUT, "a") as f:  # NPROC < 4 where 4 BMS fits at p >= 500 exceed memory
        for r in P.imap_unordered(go, [(g, s) for g in L.REGIMES for s in range(5) if (g, s) not in done and g in os.environ.get("REGS", g).split(",")]): f.write(json.dumps(r) + "\n"); f.flush()
