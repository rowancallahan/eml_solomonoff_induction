"""Side group of the family test (grid-audit notes/family_plan.md, addition of 25 December): BMS and SISSO++ on every set with at most 50 inputs.  Settings, versions, start, memory watch and host factor are those of test no. 1: new_law_drive.py (ad0d5b1f945c16ab) of synthesis, imported from SRC.
usage: NL=.. SRC=<checkout of synthesis> HOST=.. $NL/py/bin/python family_side.py setup | run TAG_qq.npz OUT.jsonl | arms OUT.jsonl ROWS.jsonl.. (rows for audit/family_grade.py)
The file must have the sha256 in TAG_sha256.json beside it.  120 reference seconds x host factor, everything up to the printed equation counts; 4 processes, 1 thread each, 8 GB resident per fit (SISSO++'s worker: 8 GB address space, as before).  A crash, an oom or a run over KILL is a failure and never rerun; host factor changed by over 20%: rows to OUT.drift.T, the file runs again.
Repairs of OUR adapters since test no. 1, no setting of a package: BMS's text without pow2 / pow3, inputs positive only if the data are (notes/bms_sign.md), fac(z) = gamma(z + 1); SISSO++ asks for at most a third of the features that exist at every number of inputs (test no. 1: only for 1 and 2), and SHARE.
BMS prior for more than 4 inputs, as written in rand_base.py: smallest number of inputs >= p, 39 above that; largest number of constants <= 10.  17 and 18 to 39 inputs have no such file (that line would crash): the one with the fewest, and 10 constants in the fit, as the grid did with 39."""
import os, sys; NL, SRC = os.environ["NL"], os.environ["SRC"]; sys.path.insert(0, SRC); import new_law_drive as W, json, time, hashlib, tempfile, resource, subprocess, numpy as np; from multiprocessing.pool import ThreadPool
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); assert sha(W.__file__)[:16] == "ad0d5b1f945c16ab"; W.__file__ = os.path.abspath(__file__); METHODS, PMAX, WORKER = ("bms", "sissopp"), 50, f"{NL}/side_sisso_dims.py"
SHARE = 6  # a setting's main fit gets 1 / SHARE of the time left, then the next lower one: the cross-validation repeats it five times.  1 = as in test no. 1
def worker():  # sisso_dims.py of test no. 1 with the rule of its docstring at every number of inputs, and the number of features
    t = open(f"{W.WT}/sissopp/sisso_dims.py").read()
    for a, b in (("    elif X.shape[1] <= 2:", "    elif X.shape[1] <= 2 or RUNG == 1:"), ("n_rung_store=2, n_rung_generate=0", "n_rung_store=RUNG, n_rung_generate=0"), ("n = min(n, probe.feature_space.n_feat // 3)", "NF['exist'] = probe.feature_space.n_feat; n = min(n, NF['exist'] // 3)"), ("assert len(M) == 3; return M", "assert len(M) == 3; NF.update(sis=n, stored=m.feature_space.n_feat); return M"), ("def fit(X, y):", "NF = dict(exist=None if RUNG else X.shape[1])\ndef fit(X, y):"), ('print("OUT " + json.dumps(out))', 'print("OUT " + json.dumps(dict(out=out, features=NF)))')): assert t.count(a) == 1, a; t = t.replace(a, b)
    return t  # features: exist = counted (not at rung 2 with 3 or more inputs, where there are always enough), sis = asked for per dimension, stored = kept in memory
def setup(): W.setup(); open(WORKER, "w").write(worker())
def check(block): h = sha(block); assert json.load(open(block.rsplit("_", 1)[0] + "_sha256.json"))[os.path.basename(block)]["file"] == h, "not the exported file"; return h[:16]
def data(block, s): check(block); Z = np.load(block); return Z[f"{s}_X"], Z[f"{s}_y"]
def bms():
    import baselines_fm as F, pandas as pd, sympy as sp; D = F.BMS_DIR; sys.path[:0] = [D, D + "/Prior"]; from bms import BMS, available_priors
    def fit(X, y, seed, B):
        t0 = time.time(); p = X.shape[1]; c = [f"x{j + 1}" for j in range(p)]; f = None
        if p <= 4: n = W.BMS_SET[p][0]
        else: A = available_priors(D + "/Prior"); nv = min((a[0] for a in A if a[0] >= p), default=39); A = [a for a in A if a[0] == nv]; q = max((a for a in A if a[1] <= 10), key=lambda a: a[1], default=min(A, key=lambda a: a[1])); n, f = min(q[1], 10), q[3]
        b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=n, prior_par=f, seed=seed, quiet=True); b.sample(max_time=B - (time.time() - t0), quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]; mu = np.asarray(t.predict(pd.DataFrame(X, columns=c)), float); raw = t.pr(show_pow=False)
        loc = dict(zip(c, sp.symbols(c, real=True, positive=bool(X.min() > 0) or None))) | {k: sp.Float(float(v), 17) for k, v in pv.items()} | dict(fac=lambda a: sp.gamma(a + 1), pow2=lambda a: a ** 2, pow3=lambda a: a ** 3)
        return dict(expr=str(sp.sympify(raw, locals=loc)), mse_train=W.err(mu, y), raw=raw, par={k: float(v) for k, v in pv.items()}, npar=n, prior=os.path.basename(b.config["prior_file"]))
    return fit
def sissopp():
    cap = lambda: resource.setrlimit(resource.RLIMIT_AS, (W.GB * 2 ** 30,) * 2)
    def work(d, mode, rung, limit):  # as in new_law_drive.py: None if killed at the limit or out of memory, any other failure is a crash
        p = subprocess.run(["timeout", "--foreground", "-s", "KILL", str(max(limit, .1)), W.SISSO_PY, WORKER, d + "/X.npy", d + "/y.npy", mode, str(rung)], capture_output=True, text=True, preexec_fn=cap); lost = p.returncode in (-9, 137) or any(q in p.stderr for q in ("MemoryError", "bad_alloc", "Unable to allocate", "Cannot allocate", "Memory allocation"))
        assert lost or p.returncode == 0, p.stderr[-600:]; return None if lost else json.loads([l for l in p.stdout.splitlines() if l.startswith("OUT ")][-1][4:])
    def one_se(mse): F = np.nan_to_num(np.array(mse, float), nan=np.inf, posinf=np.inf); m = F.mean(0); i = m.argmin(); se = np.nan_to_num(F[:, i].std(ddof=1) / np.sqrt(len(F))); return int(np.argmax(m <= m[i] + se)) + 1  # grid.py, unchanged
    def fit(X, y, seed, B):
        t0 = time.time(); left = lambda: B - (time.time() - t0); d = tempfile.mkdtemp(); np.save(d + "/X.npy", X); np.save(d + "/y.npy", y); T = []
        for rung in (2, 1, 0):
            t = time.time(); w = work(d, "fit", rung, B if SHARE == 1 else left() / SHARE); T.append([rung, round(time.time() - t, 1), bool(w)])
            if w: break
        assert w, ("no setting finished", T); t = time.time(); v = work(d, "cv", rung, 5 * B); assert v, ("cross-validation killed", T); T.append(["cv", round(time.time() - t, 1), True]); D = w["out"]; k = one_se(v["out"]); rss = lambda j: float(np.exp((D[j]["bic"] - (j + 2) * np.log(len(y))) / len(y)))
        return dict(expr=D[k - 1]["expr"], mse_train=rss(k - 1), dim=k, rung=rung, front=[q | dict(mse=rss(j), cv=float(np.mean([f[j] for f in v["out"]]))) for j, q in enumerate(D)], features=w["features"], times=T)
    return fit
def one(m, block, s, B):
    t0 = time.time(); os.chdir(f"{W.WT}/{m}"); sys.path[0] = os.getcwd(); X, y = data(block, s); f = globals()[m](); t = time.time(); r = f(X, y, int(s), float(B)); print("ROW " + json.dumps(dict(secs_raw=time.time() - t, secs_start=t - t0, p=X.shape[1], N=len(y)) | r))
def run(block, out):
    setup(); block = os.path.abspath(block); blk = check(block); Z = np.load(block); S = sorted(int(k[:-2]) for k in Z.files if k.endswith("_X") and Z[k].shape[1] <= PMAX); assert all(s < 900_000 for s in S); V, drv = W.versions(), sha(__file__)[:16]; print(os.path.basename(block), len(S), "sets with at most", PMAX, "inputs", flush=True)
    with ThreadPool(4) as P:
        while True:
            part = out + ".part"; R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r["driver"] == drv and r["block"] == blk for r in R), "rows of another version"
            F = R[0]["host_factor"] if R else W.cal(P); have = {(r["seed"], r["method"]) for r in R}; J = [(m, block, s, F) for s in S for m in METHODS if (s, m) not in have]; print("host factor", round(F, 3), len(J), "runs", flush=True); open(part, "a").close()
            for r in P.imap_unordered(lambda j: W.job(*j), J, chunksize=1):
                r |= dict(file=os.path.basename(block), host=os.environ["HOST"], host_factor=F, code=W.CODE[r["method"]], share=SHARE, driver=drv, block=blk, versions=V); R.append(r); open(part, "a").write(json.dumps(r) + "\n"); print(r["seed"], r["method"], r["status"], r["secs"], r["peak_gb"], flush=True)  # no equation in the log
            G = W.cal(P); R = [r | dict(host_factor_after=G) for r in R]; bad = abs(G / F - 1) > .2; dst = f"{out}.drift.{int(time.time())}" if bad else out
            open(dst, "w").write("".join(json.dumps(r) + "\n" for r in R)); os.remove(part); print("host factor after", round(G, 3), "DRIFT: the file runs again" if bad else "DONE", flush=True)
            if not bad: return
def arms(out, *files):  # bms; sissopp = the size chosen by cross-validation, as in test no. 1; sissopp_bic = the size with the lowest BIC, the second pick of the grid
    R = [json.loads(l) for f in files for l in open(f)]; assert len({(r["seed"], r["method"]) for r in R}) == len(R) and len({r["driver"] for r in R}) == 1; Q = []
    for r in R:
        o = {k: r[k] for k in ("seed", "status", "secs", "host")}; Q.append(o | dict(arm=r["method"], expr=r["expr"]))
        if r["method"] == "sissopp": Q.append(o | dict(arm="sissopp_bic", expr=r["expr"] and min(r["front"], key=lambda q: q["bic"])["expr"]))
    open(out, "w").write("".join(json.dumps(q) + "\n" for q in Q)); print(len(Q), "rows; not ok:", [(q["seed"], q["arm"], q["status"]) for q in Q if q["status"] != "ok"])
if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "setup": setup(); print(json.dumps(W.versions()))
    else: dict(one=one, run=run, arms=arms)[c](*a)
