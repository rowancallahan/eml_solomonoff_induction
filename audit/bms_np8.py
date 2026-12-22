"""Is BMS held back with 3 inputs?  The package ships one prior for nv = 3, with 3 constants.  All fair_term cases with 3 inputs again, with its nv4/np8 prior (8 constants; the prior holds no variable-specific terms), 120 reference seconds, grade of the audit; the grid's setting got 14 of 30.
Rule fixed before the run: more than 14 right -> the 8-constant setting is recommended for the new-law test.  usage, in the grid-linear checkout: BMS_DIR=.. bms_np8.py FACTOR -> results/audit_bms_np8.jsonl"""
import os, sys, json, time, glob; os.environ |= {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import multiprocessing, numpy as np, sympy as sp, pandas as pd, audit_cells as A
D = os.environ["BMS_DIR"]; F = float(sys.argv[1]); PRIOR, = glob.glob(D + "/Prior/*nv4.np8.*")
def one(k):
    s, c, seed = k; X, y = A.data(s, c, seed)[:2]; sys.path[:0] = [D, D + "/Prior"]; from bms import BMS; n = [f"x{j + 1}" for j in range(3)]
    t0 = time.time(); b = BMS(pd.DataFrame(X, columns=n), pd.Series(y), variables=n, npar=8, prior_par=PRIOR, seed=0, quiet=True); b.sample(max_time=120 * F, quiet=True); sec = (time.time() - t0) / F; t = b.mdl_model; pv = list(t.par_values.values())[0]
    e = sp.sympify(t.pr(show_pow=True), locals=dict(zip(n, sp.symbols("x1:4", positive=True))) | {q: sp.Float(float(v), 17) for q, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=lambda a: sp.gamma(a + 1)))
    r = A.one("bms", s, c, seed, dict(expr=str(e), exact=False, secs=sec, status="ok", fac_fixed=True), "grid-bms-c:np8"); return {q: r[q] for q in ("suite", "case", "seed", "secs", "expr", "right" if "right" in r else "strict", "lenient", "nearly")}
if __name__ == "__main__":
    K = sorted((r["suite"], r["case"], r["seed"]) for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl")) if r["suite"] == "fair_term" and r["method"] == "bms"); K = [k for k in K if A.data(*k)[0].shape[1] == 3]; assert len(K) == 30
    with multiprocessing.get_context("spawn").Pool(4, maxtasksperchild=1) as P, open(f"{A.ROOT}/results/audit_bms_np8.jsonl.part", "w") as o:
        n = 0
        for r in P.imap_unordered(one, K, chunksize=1): n += r["strict"]; print(json.dumps(r), file=o, flush=True); print(n, r["case"], r["seed"], r["strict"], r["expr"][:110], flush=True)
    os.replace(o.name, o.name.removesuffix(".part")); print("right", n, "of", len(K), "| grid setting, 3 constants: 14")
