# bench_rand.run without the lasso baselines (surrogate / VAL speed runs): python rand_lite.py GEN SEED [stub]   (cwd = code dir holding bench_rand.py)
import sys, os, json, numpy as np
sys.path.insert(0, os.getcwd()); import bench_rand as BR
from bench_unified import fit, check, key, pred, emit
gen, seed = sys.argv[1], int(sys.argv[2]); D = (BR.sim_rand if gen == "rand" else BR.rand_classic)(seed); out = dict(D["meta"], suite="rand_" + gen, truth=D["truth"], terms=D["terms"], fit_noise=BR.FIT[D["meta"]["noise_family"]])
if len(sys.argv) > 3: emit(out | dict(status="timeout" if sys.argv[4:] in ([], ["124"]) else "exit" + sys.argv[4], strict=False, numeric=False, rule_strict=False, rule_numeric=False, secs=None, rule_secs=None, rule_noise=None)); sys.exit()
g, d = fit(D["X"], D["y"], out["fit_noise"], seed=seed)
for pre, r in (("", g), ("rule_", d)):
    ok, info = check(r, D["Xt"], D["ft"], 1e-6); st = r["st"]; strict = ok and (D["meta"]["fam"] == "law" or len(st.trees) <= len(D["terms"]))
    cov = [bool(c) for c in info["covered90"]] if info else None
    out |= {pre + k: v for k, v in dict(strict=strict, numeric=bool(info and info["maxerr"] < .01), maxerr=info and info["maxerr"], key=key(st)[:300], K=len(st.trees), lp=round(st.lp, 2), bits=round(float(BR.np.sum([0]) + __import__("graph_eml").bits(st.trees, D["X"].shape[1], r["m"].w)), 1),
                                        r2_in=BR.r2(pred(st, D["Xt"]), D["ft"]), r2_ex=BR.r2(pred(st, D["Xe"]), D["fe"]), secs=round(r["secs"], 1), expanded=r["expanded"], covered90=cov, mass=round(r["mass"], 4)).items()}
emit(out | dict(rule_noise=d["noise"]))
