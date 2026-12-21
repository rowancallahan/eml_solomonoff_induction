"""Noise workstream harness (notes/noise.md). Runs in a code directory (a worktree of noise/<idea>); every job is one process with a wall cap.
usage: python noise_bench.py jobs SET OUT | xargs -P 4 -I{} sh -c '{}'     SET in sur (surrogate), srb54, autofe200, val; rows -> OUT/*.jsonl
       python noise_bench.py srb NAME NOISE | af TRUTH P N SNR SEED          one row
       python noise_bench.py table DIR [DIR ...]                             variants side by side
srb = SRBench protocol of branch srbench (PMLB, 1000 rows, 75/25, y += noise rms(y) z, 120 s, solved = sympy criterion at 3 decimals, domain-rule fit).
af = autofe branch simulator (bench_autofe.sim there, copied), exact = MAP structure refits the noiseless test mean."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, re, json, glob, time, signal, collections, urllib.request, multiprocessing as mp, numpy as np
RAW, HERE = os.path.expanduser("~/srbench_raw"), os.path.dirname(os.path.abspath(__file__))
LOST = "III_21_20 III_7_38 II_15_5 II_38_14 II_4_23 I_12_5 I_34_27".split()  # solved by fbadc8b at noise 0, not at 0.01 (results/srb_run.jsonl on branch srbench)
LOST = ["feynman_" + n for n in LOST] + ["strogatz_" + n for n in "barmag1 barmag2 glider2 lv1 predprey1 predprey2 vdp1".split()]
AF = ["linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp", "poisson-size", "gravity", "control", "single-exp-sat"]

def load(name, noise, seed=0, N=1000):
    import pandas as pd, sympy as sp
    os.makedirs(f"{RAW}/{name}", exist_ok=True)
    for f, host in ((f"{name}.tsv.gz", "media"), ("metadata.yaml", "raw")):
        if not os.path.exists(f"{RAW}/{name}/{f}"): urllib.request.urlretrieve(f"https://{host}.githubusercontent.com/{'media/' if host == 'media' else ''}EpistasisLab/pmlb/master/datasets/{name}/{f}", f"{RAW}/{name}/{f}")
    d = pd.read_csv(f"{RAW}/{name}/{name}.tsv.gz", sep="\t"); d = d.sample(min(N, len(d)), random_state=seed); cols = [c for c in d.columns if c != "target"]; X, f = d[cols].values, d["target"].values
    y = f + noise * np.sqrt(np.mean(f ** 2)) * np.random.default_rng(seed).standard_normal(len(f)); syms = {c: sp.Symbol(c) for c in cols}
    FN = dict(sqrt=sp.sqrt, exp=sp.exp, sin=sp.sin, cos=sp.cos, tan=sp.tan, tanh=sp.tanh, ln=sp.log, log=sp.log, cot=sp.cot, arcsin=sp.asin, arccos=sp.acos, arctan=sp.atan, pi=sp.pi)
    truth = sp.sympify(re.findall(r"^ {4}\S+\s*=\s*(.*)$", open(f"{RAW}/{name}/metadata.yaml").read(), re.M)[0].replace("^", "**"), locals=FN | syms)
    assert np.abs(sp.lambdify(list(syms.values()), truth, "numpy")(*X.T) - f).max() < 1e-2 * np.abs(f).max(), name
    k = int(len(f) * .75); return X[:k], y[:k], X[k:], y[k:], f[k:], truth, list(syms.values())
def _check(truth, model, q):
    import sympy as sp; rnd = lambda e: e.xreplace({a: sp.Float(round(float(a), 3)) for a in e.atoms(sp.Float)})
    q.put(bool(sp.simplify(rnd(truth - model)).is_constant()) or bool(sp.simplify(rnd(truth / model)).is_constant()))
def solved(truth, model):  # strict SRBench criterion in a child (a hung simplify is killed after 60 s = unsolved)
    q = mp.Queue(); p = mp.Process(target=_check, args=(truth, model, q)); p.start(); p.join(60)
    if p.is_alive(): p.terminate(); return False
    return q.get()
def srb(name, noise, budget=120):
    import sympy as sp, bench_unified as U, bench_suites as BS
    X, y, Xt, yt, ft, truth, s = load(name, float(noise)); t = time.time(); signal.signal(signal.SIGALRM, lambda *a: sys.exit("budget")); signal.alarm(budget + 5)
    _, d = U.fit(X, y, "normal"); signal.alarm(0); st = d["st"]; mu = U.pred(st, Xt); r2 = lambda a: float(1 - np.sum((a - mu) ** 2) / np.sum((a - a.mean()) ** 2))
    model = sp.sympify(BS.equation(st, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(s)})
    U.emit(dict(suite="srb", id=f"{name}@{noise}", p=len(s), secs=round(time.time() - t, 1), ok=solved(truth, model), acc=r2(yt) > .999, r2_clean=r2(ft), model=str(model), truth=str(truth), key=U.key(st), mass=d["mass"], mass_fam=d["mass_fam"], rule_noise=d["noise"]))

def af_sim(truth, p, N, snr, seed, Nt=2000):  # origin/autofe bench_autofe.sim, Gaussian truths only (same rng stream)
    r = np.random.default_rng([seed, p, N, snr, AF.index(truth)]); n = N + Nt; X = r.uniform(.5, 3, (n, p)); assert truth in ("linear", "lin+x1x2", "lin+x3/x4", "lin+exp", "lin+ln", "single-exp")
    lin = lambda k, lo, hi: {j: float(r.choice([-1, 1]) * r.uniform(lo, hi)) for j in r.choice(p, k, replace=False)}
    sp_ = {"lin+x1x2": lambda X: 1.5 * X[:, 0] * X[:, 1], "lin+x3/x4": lambda X: 2 * X[:, 2] / X[:, 3], "lin+exp": lambda X: 2 * np.exp(-.7 * X[:, 4]), "lin+ln": lambda X: 2 * np.log(X[:, 1]), "single-exp": lambda X: 2 * np.exp(.8 * X[:, 0])}
    c = {} if truth == "single-exp" else lin(3 if p == 5 else 5, .5, 1.5); f = 1. + sum(v * X[:, j] for j, v in c.items()) + (sp_[truth](X) if truth in sp_ else 0); y = f + r.normal(0, f[:N].std() / snr, n)
    return X[:N], y[:N], X[N:], f[N:], [("x", int(j)) for j in c] + {"lin+x1x2": [("mul", ("x", 0), ("x", 1))], "lin+ln": [("ln", ("x", 1))], "single-exp": [("exp", ("sc", ("x", 0)))]}.get(truth, [])
def gap(truth, p, N, snr, seed):
    """Score gap of an autofe miss: truth (hand-built graph, polished) minus MAP, split into evidence and prior; and for the weakest true root the evidence it adds against what it costs (g charge inside lev, bits in lpr)."""
    import bench_unified as U, graph_eml as G
    p, N, snr, seed = int(p), int(N), int(snr), int(seed); X, y, Xt, ft, T = af_sim(truth, p, N, snr, seed); r = U.fit1(X, y, "normal"); m, st = r["m"], r["st"]; tr = m.polish(m.state(0, [(e, None) for e in T]))
    drop = [m.state(0, [(e, None) for j, e in enumerate(T) if j != k]) for k in range(len(T))]; w = min(range(len(T)), key=lambda k: tr.lp - drop[k].lp)
    U.emit(dict(suite="gap", id=f"{truth}:p{p}:N{N}:snr{snr}:s{seed}", ok=U.check(r, Xt, ft, 1e-6)[0], key=U.key(st), truth_key=U.key(tr), d_lp=tr.lp - st.lp, d_lev=tr.lev - st.lev, d_lpr=tr.lpr - st.lpr,
                weakest=G.show(T[w]), weak_d_lev=tr.lev - drop[w].lev, weak_d_lpr=tr.lpr - drop[w].lpr, charge=.5 * float(np.log1p(N))))
def af(truth, p, N, snr, seed):
    import bench_unified as U
    p, N, snr, seed = int(p), int(N), int(snr), int(seed); X, y, Xt, ft, _ = af_sim(truth, p, N, snr, seed); g, d = U.fit(X, y, "normal"); ok, info = U.check(g, Xt, ft, 1e-6); st = g["st"]
    U.emit(dict(suite="af", id=f"{truth}:p{p}:N{N}:snr{snr}:s{seed}", snr=snr, ok=bool(ok), key=U.key(st), mass=g["mass"], mass_fam=g["mass_fam"], secs=round(g["secs"], 1), cov=info and info["covered90"], cov_hc3=info and info["covered90_hc3"], r2=float(1 - np.mean((U.pred(st, Xt) - ft) ** 2) / np.var(ft))))

def jobs(SET, out):
    os.makedirs(out, exist_ok=True); J = []; py = f"cd {HERE} && timeout %d python"; q = lambda s: re.sub(r"[^\w.+-]", "_", s)
    def add(tag, cap, cmd, stub): f = f"{out}/{q(tag)}.jsonl"; J.append(f"[ -s {f} ] || ({py % cap} {cmd} > {f} 2> {f}.err || echo '{json.dumps(stub | dict(error=True, ok=False))}' >> {f})")
    S = lambda nz, names: [add(f"srb_{n}@{nz}", 200, f"noise_bench.py srb {n} {nz}", dict(suite="srb", id=f"{n}@{nz}")) for n in names]
    A = lambda cells: [add(f"af_{t}_{p}_{N}_{snr}_{s}", 400, f"noise_bench.py af '{t}' {p} {N} {snr} {s}", dict(suite="af", id=f"{t}:p{p}:N{N}:snr{snr}:s{s}", snr=snr)) for t, p, N, snr, s in cells]
    R = lambda gen, seeds, cap: [J.append(f"[ -s {out}/{gen}_{s}.jsonl ] || (cd {HERE} && ulimit -v 4500000 && timeout {cap} python bench_rand.py {gen} {s} {s + 1} > {out}/{gen}_{s}.jsonl 2> {out}/{gen}_{s}.jsonl.err || python bench_rand.py stub {gen} {s} fail > {out}/{gen}_{s}.jsonl)") for s in seeds]
    B = lambda drv, suite, ks, n: [J.append(f"[ -s {out}/{suite}_{k}.jsonl ] || (cd {HERE} && SHARD={k}/{n} python {drv} {suite} > {out}/{suite}_{k}.jsonl 2> {out}/{suite}_{k}.jsonl.err)") for k in ks]
    if SET == "sur":  # fast surrogate: 14 lost SRBench problems at noise 0.01, autofe SNR 2 cells, sanity seeds 0-1, 40 DEV draws with p <= 10
        import bench_rand as BR
        S(.01, LOST); A([(t, 5, N, 2, s) for t in ("lin+x1x2", "single-exp", "lin+ln") for N in (200, 1000) for s in range(3)]); B("bench_unified.py", "sanity", [c * 10 + s for c in range(8) for s in range(2)], 80)
        R("rand", [s for s in range(2000, 2200) if BR.draw(s)["meta"]["p"] <= 10][:30], 180); R("classic", [s for s in range(2000, 2100) if BR.draw(s, "law")["meta"]["p"] <= 10][:10], 180)
    if SET == "srb54": names = open("data/srbench_names.txt").read().split(); F = [n for n in names if n.startswith("feynman")]; S(0., sub := F[::3] + [n for n in names if n.startswith("strogatz")]); S(.01, sub)
    if SET == "autofe": A([(t, p, N, snr, s) for t in AF[:6] for p in (5, 10) for N in (200, 1000) for snr in (10, 2) for s in range(3 if p == 5 else 2)])
    if SET == "sanity": B("bench_unified.py", "sanity", range(80), 80)
    if SET == "classic": B("bench_unified.py", "classic", range(240), 240)
    if SET == "wide": B("bench_suites.py", "wide", range(108), 108)
    if SET == "val": R("rand", range(900000, 900200), 300); R("classic", range(900000, 900100), 300)
    print("\n".join(J))

def rows(d): return [json.loads(l) for f in (sorted(glob.glob(f"{d}/*.jsonl")) if os.path.isdir(d) else [d]) for l in open(f) if l.strip()]  # a job directory or its concatenation
def pack(*dirs): [open(f"results/noise_{os.path.basename(d.rstrip('/'))}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows(d))) for d in dirs]
def norm(r):  # one schema: suite, id, ok, mass, secs, snr, cov
    if r.get("suite", "").startswith("rand"): return dict(suite=r["suite"], id=str(r["seed"]), ok=bool(r["rule_strict"]), num=bool(r["rule_numeric"]), secs=r.get("rule_secs"), snr=r["snr"], fam=r["noise_family"], mass=r.get("rule_mass"), mass_fam=r.get("rule_mass_fam"), cov=r.get("rule_cov"), cov_hc3=r.get("rule_cov_hc3"), error="status" in r)
    if r["suite"] in ("sanity", "classic", "wide"): return dict(suite=r["suite"], id=str([r.get(k) for k in ("kind", "target", "p", "dense", "lvl", "nz", "seed")]), ok=bool(r.get("passed", r["recovered"])), secs=r["secs"], mass=r["mass"], mass_fam=r.get("mass_fam"), cov=r["refit"] and r["refit"]["covered90"], cov_hc3=r["refit"] and r["refit"].get("covered90_hc3"), snr=r.get("lvl", r.get("nz")))
    return r
def cal(R, k):  # Brier and ECE (5 bins) of the reported mass k against recovery
    m = np.array([r[k] for r in R if r.get(k) is not None]); o = np.array([r["ok"] for r in R if r.get(k) is not None], float)
    if not len(m): return "-"
    return f"{np.mean((m - o) ** 2):.3f} / {sum(abs(o[b].mean() - m[b].mean()) * b.mean() for lo in np.arange(0, 1, .2) if (b := (m > lo) & (m <= lo + .2 + 1e-9)).any()):.3f}"
def table(*dirs):
    T = {os.path.basename(d.rstrip("/")).replace("noise_", "").replace(".jsonl", ""): {(r["suite"], r["id"]): r for r in map(norm, rows(d))} for d in dirs}; base = next(iter(T.values()))
    cv = lambda R, k: f"{np.mean(c):.3f} ({len(c)})" if (c := [x for r in R if r.get(k) for x in r[k]]) else "-"
    for suite in sorted({k[0] for t in T.values() for k in t}):
        print(f"\n### {suite}\n| variant | n | recovered | on base's rows | lost / gained vs base | Brier / ECE (state mass) | Brier / ECE (family mass) | 90% cov | 90% cov HC3 | median s | errors |\n|" + "---|" * 11)
        for v, t in T.items():
            R = [r for k, r in t.items() if k[0] == suite]; C = [k for k in t if k[0] == suite and k in base]
            print(f"| {v} | {len(R)} | {sum(r['ok'] for r in R)} | {sum(t[k]['ok'] for k in C)}/{len(C)} | {sum(base[k]['ok'] and not t[k]['ok'] for k in C)} / {sum(t[k]['ok'] and not base[k]['ok'] for k in C)} | {cal(R, 'mass')} | {cal(R, 'mass_fam')} | {cv(R, 'cov')} | {cv(R, 'cov_hc3')} | {np.median([r['secs'] for r in R if r.get('secs')] or [np.nan]):.1f} | {sum(bool(r.get('error')) for r in R)} |")
        for key in sorted({r.get("snr") for t in T.values() for k, r in t.items() if k[0] == suite} - {None}, key=str): print(f"  snr/level {key}: " + ", ".join(f"{v} {sum(r['ok'] for k, r in t.items() if k[0] == suite and r.get('snr') == key)}/{sum(k[0] == suite and r.get('snr') == key for k, r in t.items())}" for v, t in T.items()))
def rob(kind, truth, seed, N=200, snr=10):
    """OPTIONAL Student-t check: autofe truth, p = 5; kind t3 (t(3) noise, sd(f) / snr) or out (Normal noise + 5% of rows shifted by +-5 sd(f)); Normal fit vs Student fit and which the evidence picks."""
    import bench_unified as U
    seed, N, snr = int(seed), int(N), float(snr); X, yc, Xt, ft, T = af_sim(truth, 5, N, 10 ** 9, seed); r = np.random.default_rng([seed, 7]); sd = np.std(yc) / snr  # snr 1e9 in the simulator: yc is f
    y = yc + (sd / np.sqrt(3) * r.standard_t(3, N) if kind == "t3" else sd * r.standard_normal(N) + (r.random(N) < .05) * r.choice([-1, 1], N) * 5 * np.std(yc)); out = dict(suite="rob", id=f"{kind}:{truth}:s{seed}", snr=kind)
    for nz in ("normal", "student"):
        g = U.fit1(X, y, nz); ok, info = U.check(g, Xt, ft, 1e-6); tr = g["m"].polish(g["m"].state(0, [(e, None) for e in T])); out[nz + "_gap"] = tr.lp - g["st"].lp; out |= {nz: dict(ok=bool(ok), key=U.key(g["st"]), logZ=g["logZ"], cov=info and info["covered90"], secs=round(g["secs"], 1))}
    U.emit(out | dict(ok=out["student"]["ok"], pick=max(("normal", "student"), key=lambda n: out[n]["logZ"])))
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
