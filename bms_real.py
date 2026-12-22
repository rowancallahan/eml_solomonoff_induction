"""BMS on the 28 real data sets of real_mae.py (grid-mae: loader, split, scoring, prior choice unchanged), 120 reference s x host factor (results/grid_host_bl-grid.jsonl).
usage: BMS_DIR=... python bms_real.py run > /dev/null   (4 processes, resumable) -> results/grid_bms_real120.jsonl;  python bms_real.py one NAME (child)
Full equation: str(tree) + parameter values at full precision (eq), as real_mae.bms."""
import os, sys, json, time, subprocess
from multiprocessing.pool import ThreadPool
F = json.loads(open("results/grid_host_bl-grid.jsonl").read())["factor"]; BUDGET = round(120 * F); OUT = "results/grid_bms_real120.jsonl"
import real_mae as R

def bms(X, y):  # real_mae.bms with max_time = BUDGET; parameter values printed with repr
    import numpy as np, pandas as pd; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; from bms import BMS, available_priors
    p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; A = available_priors(d + "/Prior"); nv = min(a[0] for a in A if a[0] >= p); A = [a for a in A if a[0] == nv]; pr = max([a for a in A if a[1] <= 10] or [min(A, key=lambda a: a[1])], key=lambda a: a[1])
    b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=min(pr[1], 10), prior_par=pr[3], seed=0, quiet=True); b.sample(max_time=BUDGET, quiet=True); t = b.mdl_model
    pv = {k: {q: repr(float(v)) for q, v in d_.items()} for k, d_ in t.par_values.items()}
    return (lambda Z: np.asarray(t.predict(pd.DataFrame(Z, columns=c)), float)), int(t.size), str(t) + " | " + json.dumps(pv)

def go(n):
    t = time.time(); p = subprocess.run(["timeout", str(BUDGET + 300), sys.executable, "bms_real.py", "one", n], capture_output=True, text=True)
    r = json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else dict(secs=round(time.time() - t, 1), in_=1., ex=1., status="timeout" if p.returncode == 124 else "crash", err=p.stderr[-300:])
    return dict(dataset=n, method="bms", budget=BUDGET, host_factor=F, dev=True) | r | dict(secs_ref=round(r["secs"] / F, 1))

if __name__ == "__main__":
    if sys.argv[1] == "one": R.bms = bms; R.one(sys.argv[2], "bms"); sys.exit()
    assert os.path.isdir(os.environ["BMS_DIR"]); done = {json.loads(l)["dataset"] for l in open(OUT)} if os.path.exists(OUT) else set()
    with ThreadPool(4) as P, open(OUT, "a") as f:
        for r in P.imap_unordered(go, [n for n in R.names() if n not in done]): f.write(json.dumps(r) + "\n"); f.flush()
