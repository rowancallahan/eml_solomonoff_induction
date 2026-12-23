"""One recovery rule for every method, v2 included -> results/audit_cells.jsonl.   usage: cd grid-linear checkout (data loaders); python audit_cells.py refresh = git fetch, judge only new or changed rows (4 processes) -> results/audit_rows.jsonl, results/audit_cells.jsonl
A fitted formula = a + sum b_k term_k(x; c).  All constants (a, b_k, c; a missing a counts as 0, a missing b_k as 1) are refit to the noiseless f on the check points.
 match   max rel. error < 1e-6, and no additive term larger than 1000 max|f| (excludes limits such as C x^.0001 - C for ln x)
 junk    a term or an inner constant that has no effect after the refit
 near    the FITTED formula is the truth up to estimation error: every constant moves by <= 5%, or  N mean((fit - f)^2 at the training inputs) <= 10 k mean((y - f)^2), k = number of constants (expected value 1 x k for a least-squares fit)
Three disjoint columns (fixed; null = the stored text was cut, or none was stored):
 right       match, no junk, near.  linreg: exactly the true inputs, product included
 nearly      not right, but RMS error / sd(truth) < 1% on BOTH the in-range and the extrapolation points of grid_mae.data(), with at most 2x the truth's nodes (truths.nodes on both)
 right_form  match only: right form, badly fitted or with junk.  Never added to the other two
close_fit (nguyen) = max |fit - f| < 1% of max |f| (the old count).  v2 rows without stored constants (new_forms, fair_term, random; v2_new): the stored structure is refit to the training data under its stored noise family first.
v2_new = the always-answering version (speed 0de6748): its grid runs (branch additive-regress), then the 31 reruns of v2's runs without an answer at 120 s; missing rows are COPIED from v2 (copied = true).
Before grading, constants that are numerically zero are dropped (dust).
srbench: the same three columns on the noise-free truth; official = the SRBench check as stored by its runner.  Methods with _600 had 600 s.
linreg: exactly the true inputs, product included, for both.  nguyen: the same rule; close_fit = max |fit - f| < 1% of max |f| (the old count).
v2 rows without stored constants (new_forms, fair_term, random): the stored structure is refit to the training data under its stored noise family first."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, re, types, subprocess, collections, functools, hashlib, multiprocessing; sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; sys.modules["bench"] = types.SimpleNamespace(TARGETS={})
import numpy as np, sympy as sp
from scipy.optimize import least_squares
np.seterr(all="ignore"); TOL, BIG = 1e-6, 1e3
GRID = "classic wide autofe odd poisson nguyen new_forms fair_term random srbench0 srbench1".split(); SR = ("srbench0", "srbench1")
SRC = {  # method -> suite -> branch:file; pick() takes the rescaled file once it is complete, else its _raw120 version, else the partial rescaled one
 "v2": dict(classic="grid-v2-classic", wide="grid-v2-wide", poisson="grid-v2-wide") | {s: "rand-bench-2" for s in ("autofe", "odd", "nguyen", "new_forms", "fair_term", "random")},
 "pysr": dict(classic="grid-trig-pysr-a", new_forms="grid-pysr-a", fair_term="grid-pysr-b", random="grid-pysr-b") | {s: "grid-trig-pysr-b" for s in ("wide", "autofe", "odd", "poisson", "nguyen")},
 "operon": dict(new_forms="bl-grid", fair_term="grid-operon-gplearn", random="grid-operon-gplearn", wide="grid-v2-wide") | {s: "grid-trig-operon" for s in ("classic", "autofe", "odd", "poisson", "nguyen")},
 "bms": dict(classic="grid-bms-a", poisson="grid-bms-a", nguyen="grid-bms-b", new_forms="grid-bms-b", fair_term="grid-bms-c", random="grid-bms-c", wide="grid-bms-a", odd="grid-bms-a", autofe="grid-bms-a"),
 "gplearn": {s: "grid-operon-gplearn" for s in ("new_forms", "fair_term", "poisson", "random")} | {s: "bl-grid" for s in ("classic", "wide", "odd", "autofe")} | dict(nguyen="report")} | {m: {s: "grid-sisso-sindy-autofeat" for s in GRID} for m in ("sissopp", "sindy", "autofeat")} | {m: {s: "grid-linear" for s in GRID} for m in ("boom", "susier", "lasso")}
OLD = {m: "bl-grid" for m in ("bms", "gplearn", "sissopp")}  # bl-grid rows for the suites without a newer file
N = dict(linreg=60, classic=240, wide=108, autofe=21, odd=16, poisson=48, nguyen=36, new_forms=210, fair_term=120, random=102, srbench0=54, srbench1=54)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); has = functools.cache(lambda b: set(subprocess.run(["git", "ls-tree", "--name-only", f"origin/{b}", "results/"], capture_output=True, text=True, check=True).stdout.split()))
def pick(m, s, b):
    f = f"grid_{m}_{s}"; new = f"results/{f}.jsonl" in has(b) and any(r.get("status") != "timeout" for r in show(b, f));  # a file of time-outs only (SISSO++ linreg, rung 2) waits for its rerun
    raw = next((f + x for x in ("_rung2", "_raw120", "_bic", "_3dec") if f"results/{f}{x}.jsonl" in has(b)), None); n = len({(r["case"], r["seed"]) for r in show(b, f)}) if new else 0; assert n <= N[s], (m, s, n)
    return f"{b}:{f}" if n >= N[s] - 40 * ((m, s) == ("bms", "classic")) or new and not raw else f"{b}:{raw}" if raw else None
show = lambda b, f: [r if r.get("suite") != "classic" or "case" in r else dict(r, case=f"{r['target']}|{r['noise']}") for r in map(json.loads, subprocess.run(["git", "show", f"origin/{b}:results/{f}.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines())]

@functools.lru_cache(maxsize=4)
def points(s, c, k):  # training data, [(in-range X, f), (extrapolation X, f) or None]
    import grid_mae as GM; return GM.data(s, c.split("|")[0] if s == "random" else c, k)
def dust(e, xs, X):  # drop constants that are numerically zero: |c| < 1e-4 and setting c = 0 changes the formula by < 1e-6 of its largest value (Float32 leftovers on noise-free data); every method alike
    F = lambda e: np.broadcast_to(np.asarray(sp.lambdify(xs, e, ["numpy", "scipy"])(*X.T), float), len(X)); f = F(e)
    for a in sorted((a for a in e.atoms(sp.Float) if abs(a) < 1e-4), key=abs): q = e.xreplace({a: sp.Integer(0)}); e = q if q.free_symbols and not q.has(sp.zoo, sp.nan, sp.I) and np.abs(F(q) - f).max() < 1e-6 * np.abs(f).max() else e
    return e
def grade(e, xs, s, c, k):  # -> sizes, relative RMS errors, "values" route
    import truths as T; X, y, pts = points(s, c, k); t = T.sym(s, c, k, X.shape[1]); g = sp.lambdify(xs, e, ["numpy", "scipy"]); q = [None if p is None else float(np.nan_to_num(np.sqrt(np.mean(np.abs(np.asarray(g(*p[0].T)) - p[1]) ** 2)) / p[1].std(), nan=1e9, posinf=1e9)) for p in pts]; n, nt = T.nodes(e), T.nodes(t)
    return dict(nodes=n, nodes_truth=nt, rms_in=q[0], rms_ex=q[1], values=bool(q[1] is not None and max(q) < .01 and n <= 2 * nt), truth=str(t.xreplace({a: sp.Float(a, 5) for a in t.atoms(sp.Float)}))[:300])
@functools.lru_cache(maxsize=4)
def data(s, c, k):  # -> X, y, Xc, fc
    import lin_grid as LG, bl_grid as B, grid_mae as GM
    if s in ("autofe", "odd"): return B.data(s, c, k)[:4]
    if s in (*SR, "linreg"): X, y, P = points(s, c, k); return X, y, *P[0]
    X, y, D = LG.data(s, f"{c.split('|')[0]}|{k}" if s == "random" else c, k); return X, y, D["Xt"], np.asarray(D["ft"], float)

def judge(e, xs, X, y, f, Xc, fc):  # f: noiseless truth at the training inputs
    T = [t.as_coeff_Mul() for t in sp.Add.make_args(e)]; a0 = float(sum(c * t for c, t in T if not t.free_symbols)); T = [(float(c), t) for c, t in T if t.free_symbols]
    fl = sorted({q for _, t in T for q in t.atoms(sp.Float)}, key=float); cs = sp.symbols(f"k0:{len(fl)}"); n, m = len(fl), len(T); g = sp.lambdify([cs, xs], [t.xreplace(dict(zip(fl, cs))) for _, t in T], ["numpy", "scipy"]); z0 = np.array([float(q) for q in fl]); b0 = np.array([a0] + [c for c, _ in T])
    def A_(th, X): A = np.column_stack([np.ones(len(X))] + [np.broadcast_to(np.asarray(v, dtype=float), len(X)) for v in g(list(th), list(X.T))]); return np.clip(np.nan_to_num(A, nan=1e6, posinf=1e12, neginf=-1e12), -1e12, 1e12)
    s, sd = np.abs(fc).max(), fc.std(); fit_c = A_(z0, Xc) @ b0; close = bool(np.abs(fit_c - fc).max() < .01 * s)
    if m + n > 60: return dict(match=False, junk=None, near=None, close=close, err=None, skipped=True)
    def proj(th, X, f): A = A_(th, X); w = np.abs(A).max(0) + 1e-300; b = np.linalg.lstsq(A / w, f, rcond=1e-14)[0] / w; return A, b, np.nan_to_num((A @ b - f) / s, nan=1e3, posinf=1e3, neginf=-1e3)
    solve = lambda th, X, f, it: least_squares(lambda t: proj(t, X, f)[2], th, x_scale="jac", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=it).x
    best = (np.inf, z0); e0 = np.abs(proj(z0, Xc, fc)[2]).max()
    if n and e0 < 5:
        for k in range(3):
            th = solve(z0 * (1 + .1 * k * np.random.default_rng(k).standard_normal(n)), Xc[:400], fc[:400], 80); th = solve(th, Xc, fc, 15); err = np.abs(proj(th, Xc, fc)[2]).max(); best = min(best, (err, th), key=lambda q: q[0])
            if err < TOL or best[0] > .3: break
    else: best = (e0, z0)
    err, th = best; A, b, _ = proj(th, Xc, fc); size = np.abs(b[1:]) * A[:, 1:].std(0) / sd; match = bool(err < TOL and (np.abs(b[1:]) * np.abs(A[:, 1:]).max(0)).max() < BIG * s); out = dict(match=match, err=float(err), close=close, junk=None, near=None)
    if not match: return out
    dead = [i for i in range(n) if abs(th[i]) < 1e-8 or np.abs(A_(np.where(np.arange(n) == i, th * 1.001, th), Xc) @ b - fc).max() / s < 1e-8]; move = np.abs(np.r_[b[1:] / b0[1:], th / z0] - 1).max(); r = A_(z0, X) @ b0
    ratio = float(len(y) * np.mean((r - f) ** 2) / ((1 + m + n) * np.mean((y - f) ** 2) + 1e-300)); return out | dict(junk=bool(size.min() < 1e-6 or dead), near=bool((move <= .05 and abs(b[0] - a0) <= .05 * max(sd, abs(b[0]))) or ratio <= 10), move=float(move), ratio=ratio)

def tree(s):  # inverse of graph_eml.show
    from fractions import Fraction as Fr
    def go(i):
        if s[i] == "x": j = re.match(r"x(\d+)", s[i:]); return ("x", int(j[1]) - 1), i + j.end()
        if s[i] == "(":
            j = re.match(r"\((-?[\d/]+|c) \+ ", s[i:]); a, i = go(i + j.end()); assert s[i] == ")"; return ("sh", a, *([] if j[1] == "c" else [Fr(j[1])])), i + 1
        if j := re.match(r"(-?[\d/]+|c)\*", s[i:]): a, i = go(i + j.end()); return ("sc", a, *([] if j[1] == "c" else [Fr(j[1])])), i
        if s[i] == "1": return ("1",), i + 1
        j = re.match(r"(\w+)\(", s[i:]); o, i, A = j[1], i + j.end(), []
        while True:
            a, i = go(i); A.append(a)
            if s[i] == ")": return (o, *A), i + 1
            assert s[i:i + 2] == ", ", (s, i); i += 2
    top = s.startswith("exp: "); s = s.removeprefix("exp: "); R, i = [], 0
    while i < len(s): a, i = go(i); R.append(a); assert s[i:i + 3] in ("", " + "), (s, i); i += 3
    return int(top), tuple(R)
def v2_expr(key, X, y, noise):  # best training fit of the stored structure
    import graph_eml as G, bench_suites as BS, bench_unified as U
    top, R = tree(key); assert U.key(types.SimpleNamespace(top=top, trees=R)) == key; M = G.Model(X, y, noise); n = sum(map(G.nth, R)); rng = np.random.default_rng(0)
    S = [np.ones(0)] if n == 0 else [np.array(z) for z in ([.5] * n, [1.] * n, [-1.] * n, [2.] * n, [.1] * n)] + list(rng.choice([-1, 1], (300, n), p=[.3, .7]) * np.exp(rng.uniform(-3, 2, (300, n))))
    q = max((M.fit(top, R, z) for z in S), key=lambda q: q[0]); return BS.equation(types.SimpleNamespace(top=top, trees=R, v=q[1]), X.shape[1])

def rows():  # every row, and for Operon at 120 s a side row with its own default pick (MDL at noise sd 1, stored as "mdl" of the front members)
    for q in rows_():
        yield q
        if q[0] == "operon" and q[4].get("front"): yield "operon_default", *q[1:]
def rows_():  # method, suite, case, seed, stored verdict, secs, expression or None, status, source
    have = {(m, s): w for m, D in SRC.items() for s, b in D.items() if (w := pick(m, s, b))}
    if len(show("bl-grid", "grid_bms_random120")) == N["random"]: have["bms", "random"] = "bl-grid:grid_bms_random120"  # rerun at the scaled budget, once complete
    if len(show("grid-bms-b", "grid_bms_fair_term")) == N["fair_term"]: have["bms", "fair_term"] = "grid-bms-b:grid_bms_fair_term"
    for m in ("sindy", "gplearn", "autofeat", "sissopp", "bms"):  # an unfinished rerun never replaces a complete old column
        for s in ("wide", "odd", "autofe") if m == "bms" else ("classic", "wide", "odd", "autofe") if m in OLD else ("classic",):
            if (m, s) in have and len({(r["case"], r["seed"]) for r in show(*have[m, s].split(":"))}) < N[s]: del have[m, s]
    for (m, s), w in have.items():
        for r in {(r["method"], r["case"], r["seed"]): r for r in sorted(show(*w.split(":")), key=lambda r: bool(r.get("front")))}.values():  # a repeated key: the row with the front
            yield r["method"], s, r["case"], r["seed"], r, w
            if m == "pysr" and (r.get("front") or "front" in r and r["exact"]): yield r["method"] + "_pick", s, r["case"], r["seed"], r, w  # same fit, pysr_pick.py on the stored front; front null + exact: the default pick is ASSUMED to be the length pick too
    yield from linrows(); yield from srbrows()
    U = {}  # random at 600 reference seconds, several hosts: a row with its front beats one without
    for b, f in (("random-600", "grid_pysr_random600"), ("grid-trig-pysr-b", "random600_pysr"), ("grid-trig-pysr-b", "random600_operon"), ("random-600", "grid_operon_random600"), ("grid-bms-c", "grid_bms_random600"), ("random-600-b", "grid_pysr_random600_b"), ("grid-v2-classic", "grid_pysr_random600_c")):
        for r in show(b, f):
            k = r["method"], r["case"], r["seed"]
            if k not in U or r.get("front") and not U[k][0].get("front"): U[k] = r, f"{b}:{f}"
    for (m, c, k), (r, w) in U.items():
        yield m + "_600", "random", c, k, r, w
        if m == "pysr" and r.get("front"): yield "pysr_600_pick", "random", c, k, r, w
    new = {(r["case"], r["seed"]) for r in show("grid-bms-a", "grid_bms_classic")}
    for r in show("bl-bms", "fm_bms_classic"):  # the 5% noise, seed 0 block of BMS classic: old rows (120 s, not scaled) until the rerun has them
        if r["noise"] == .05 and r["seed"] == 0 and (f"{r['target']}|{r['noise']}", 0) not in new: yield "bms", "classic", f"{r['target']}|{r['noise']}", 0, dict(r, exact=r["recovered"], status="ok"), "bl-bms:fm_bms_classic"
    for m, b, f, x0 in (("sindy", "main", "classic_sindy", 0), ("gplearn", "main", "classic_gplearn", 0), ("autofeat", "baselines", "fm_classic", 1), ("sissopp", "bl-ref", "bl_ref_classic_sissopp", 1)):  # classic columns that were run before the grid, until the grid file is complete
        if (m, "classic") not in have:
            Q = {(r["target"], r["noise"], r["seed"]): r for r in show(b, f) if r["method"] == m}; assert len(Q) == 240, (m, len(Q))
            for (c, l, k), r in Q.items(): yield m, "classic", f"{c}|{l}", k, dict(r, exact=r["recovered"], status="ok" if r.get("expr") else r.get("status", "empty"), x0=x0), f"{b}:{f}"
    V = {}; done = set()  # v2_new: grid runs of the new version first; the 31 reruns and the copies only fill suites that are not complete
    for s in GRID + ["linreg"]:
        if f"results/grid_v2new_{s}.jsonl" in has("additive-regress"):
            Q = show("additive-regress", f"grid_v2new_{s}"); V |= {(s, r["case"], r["seed"]): (r, f"additive-regress:grid_v2new_{s}") for r in Q}; assert len({(r["case"], r["seed"]) for r in Q}) == len(Q) <= N[s]
    for r in map(json.loads, subprocess.run(["git", "show", "origin/speed:results/speed/anytime/noanswer31_ref120.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()): V.setdefault((r["suite"], r["case"], r["seed"]), (r, "speed:anytime"))
    for s in GRID + ["linreg"]:  # combined version = v2_new + factor screen
        b = {"wide": "noise"}.get(s, "search-additive")
        if f"results/grid_combined_{s}.jsonl" in has(b):
            Q = show(b, f"grid_combined_{s}"); assert len({(r["case"], r["seed"]) for r in Q}) == len(Q) <= N[s] and {r["mode"] for r in Q} == {"main"}
            for r in Q:
                if "ModuleNotFoundError" not in r["status"]: yield "combined", s, r["case"], r["seed"], r, f"{b}:grid_combined_{s}"
    for (s, c, k), (r, w) in V.items(): yield "v2_new", s, c, k, dict(r, expr=r["expr"] if "constants" in r else r["key"]), w
    for i in range(4):
        for r in show("bl-grid", f"blgrid_{i}"):
            if r["method"] in OLD and r["suite"] in N and (r["method"], r["suite"]) not in have: yield r["method"], r["suite"], r["case"], r["seed"], r | dict(status="ok"), "bl-grid:blgrid"
def linrows():  # one row per method, case, seed: earlier sources win, failed reruns only fill gaps
    L = {}; bad = ("oom", "timeout")
    def P(b, f, ok=lambda r: True): [L.setdefault((r["method"], linreg(r["method"], r)[1], r["seed"]), (r, f"{b}:{f}")) for r in show(b, f) if ok(r)]
    P("grid-v2-wide", "grid_v2_linreg"); whole = lambda b, f: f"results/{f}.jsonl" in has(b) and len(show(b, f)) == N["linreg"]
    P("bl-grid", "grid_bms_linreg120", lambda r: r["status"] == "ok")
    P("grid-pysr-a", "grid_pysr_linreg" if whole("grid-pysr-a", "grid_pysr_linreg") else "grid_pysr_linreg_nofront"); [P(b, "grid_operon_linreg") for b in ("grid-v2-wide", "grid-trig-operon") if whole(b, "grid_operon_linreg")]; P("grid-linear", "grid_boom_linreg"); P("grid-linear", "grid_lasso_linreg"); P("grid-linear", "grid_susier_linreg", lambda r: r["status"] not in bad)
    [P(*w.split(":")) for m in ("sissopp", "sindy", "autofeat") if (w := pick(m, "linreg", "grid-sisso-sindy-autofeat"))]; P("report", "grid_gplearn_linreg"); [P("bl-ref", f"bl_ref_linreg_{x}") for x in "abc"]; P("bl-ref", "fm_linreg", lambda r: r["method"] in ("operon", "gplearn", "bms", "ss", "susie", "susie_pairs", "lasso")); P("grid-linear", "grid_susier_linreg", lambda r: r["status"] in bad); P("bl-grid", "grid_bms_linreg120", lambda r: r["status"] != "ok")
    for (m, c, k), (r, w) in L.items():
        yield m, "linreg", c, k, r, w
        if m == "pysr" and r.get("front"): yield "pysr_pick", "linreg", c, k, r, w
def srbrows():  # seed 0 on the 54 problems; v2 at 600 s = its 600 s runs, plus the runs already solved at 120 s (they were not repeated)
    import srbench as S; L = {}; yield_ = []; ok = lambda r: r["problem"] in S.SUBSET and r["seed"] == 0 and r["method"] in ("v2b", "operon", "bms", "gplearn", "pysr"); assert len(S.SUBSET) == 54
    for f in ("srb_run600", "srb_run601", "srb_pysr600", "srb_pysr600b", "srb_pysr600_n001", "srb_bms600_n001", "srb_bms600_n001b", "srb_run"):
        for r in sorted(filter(ok, show("srbench", f)[::-1 if f.startswith("srb_pysr600") else 1]), key=lambda r: r.get("error") == "hard timeout"):  # a rerun beats a lost row; PySR at 600 s: the newest row counts (19 reruns)
            m = r["method"].replace("v2b", "v2"); s = {0.: "srbench0", .01: "srbench1"}[r["noise"]]; m2 = m + "_600" * (r["budget"] > 120); q = dict(r, expr=r.get("model"), exact=r["solved"], status="lost" if r.get("error") == "hard timeout" else "error" if "error" in r else "ok"); L.setdefault((m2, s, r["problem"]), (q, f"srbench:{f}"))
            if m == "v2" and f == "srb_run" and s == "srbench0" and r["solved"]: L.setdefault(("v2_600", s, r["problem"]), (q, f"srbench:{f}"))
    for s in SR:  # PySR at 120 reference seconds, with fronts, once complete
        B = [b for b in subprocess.run(["git", "for-each-ref", "--format=%(refname:lstrip=3)", "refs/remotes/origin"], capture_output=True, text=True, check=True).stdout.split() if b != "HEAD" and "holdout" not in b and f"results/grid_pysr_{s}.jsonl" in has(b)]  # the runner's branch is not fixed
        B = [b for b in B if len(show(b, f"grid_pysr_{s}")) == 54]; assert len({json.dumps(sorted(show(b, f"grid_pysr_{s}"), key=str)) for b in B}) <= 1, (s, B)
        if B:
            b = B[0]; Q = show(b, f"grid_pysr_{s}")
            for r in Q: yield_ += [("pysr", s, r["case"], r | dict(model=r["expr"], solved=r["exact"]), f"{b}:grid_pysr_{s}")] + [("pysr_pick", s, r["case"], r | dict(solved=r["exact_pick"]), f"{b}:grid_pysr_{s}")] * bool(r["front"])  # "model": the default pick is in the data's column names, the front in x1, x2, ...
    for m, s, c, q, w in yield_: yield m, s, c, 0, q, w
    for (m, s, c), (r, w) in L.items():
        if m in ("operon", "operon_600", "bms"): continue  # operon: old default pick without a front; bms: 120 wall seconds on an unmeasured host; both replaced below
        yield m, s, c, 0, r, w
        if m == "pysr_600" and s == "srbench1": f = (r.get("info") or {}).get("front") or []; yield "pysr_600_pick", s, c, 0, {k: v for k, v in r.items() if k != "model"} | dict(front=f, expr=r["expr"] if f else ""), w  # a failed run has no front: no answer
    for r in map(json.loads, subprocess.run(["git", "show", "origin/speed:results/speed/srb54_combined_d0c08b9_ref600.jsonl"], capture_output=True, text=True, check=True).stdout.splitlines()):  # combined, clean, 600 s; secs were raw on a 1.37x slower host
        yield "combined_600", "srbench0", r["problem"], 0, r | dict(expr=r["model"], exact=r["solved"], secs=r["secs"] / 1.37, status="ok"), "speed:srb54_combined_d0c08b9_ref600"
    Q = show("grid-bms-a", "srb_bms120ref"); assert len({(r["problem"], r["noise"]) for r in Q}) == len(Q) == 108
    for r in Q: yield "bms", {0.: "srbench0", .01: "srbench1"}[r["noise"]], r["problem"], 0, r | dict(expr=r["model"], exact=r["solved"], status="ok", fac_fixed=True), "grid-bms-a:srb_bms120ref"
    L_ = {(r["suite"], r["problem"]): r for r in map(json.loads, open(f"{ROOT}/results/audit_operon_srb.jsonl"))}  # Operon at 120 s with fronts: official check of our pick and truth on the front, from operon_srb.py
    for r in show("grid-trig-operon", "grid_operon_srbench"):
        s = {0.: "srbench0", .01: "srbench1"}[r["noise"]]; q = L_[s, r["problem"]]; yield "operon", s, r["problem"], 0, {k: v for k, v in r.items() if k != "model"} | dict(solved=q["solved"], exact=q["solved"], front_exact=q["front_exact"]), "grid-trig-operon:grid_operon_srbench"
    L6 = {(r["suite"], r["problem"]): r for r in map(json.loads, open(f"{ROOT}/results/audit_operon_srb600.jsonl"))}
    for r in show("srbench", "srb_operon600_n0") + show("srbench", "srb_operon600_n001") + show("srbench", "srb_operon600_n001b"):
        s = {0.: "srbench0", .01: "srbench1"}[r["noise"]]; q = L6[s, r["problem"]]; b = {k: v for k, v in r.items() if k not in ("model", "info")} | dict(front_exact=q["front_exact"]); yield "operon_600", s, r["problem"], 0, b | dict(front=r["info"]["front"], solved=q["solved"], exact=q["solved"]), "srbench:srb_operon600"
        yield "operon_default_600", s, r["problem"], 0, b | dict(expr=r["info"]["front"][q["default"]]["expr"].replace("^", "**"), solved=q["default_solved"], exact=q["default_solved"]), "srbench:srb_operon600"
    for s in SR:  # combined at 120 reference seconds (secs are already scaled); solved = None: the official check gave no answer, counted as no
        Q = show("additive-regress", f"grid_combined_{s}"); assert len(Q) == 54 and {(r["code"], r["budget"]) for r in Q} == {("d0c08b9", 120)}
        for r in Q: yield "combined", s, r["problem"], 0, r | dict(expr=r["model"], exact=r["solved"]), f"additive-regress:grid_combined_{s}"
    if "results/srb54_noise1_0de6748.jsonl" in has("noise"):  # history: the version of v2_new at 600 s, 1% noise
        for r in show("noise", "srb54_noise1_0de6748"): yield "v2_new_600", "srbench1", r["problem"], 0, r | dict(model=r["equation"], expr=r["equation"], exact=r["strict"], solved=r["strict"]), "noise:srb54_noise1_0de6748"
def one(m, s, c, k, r, w):
    if m.startswith("operon") and r.get("front") and not r.get("expr"): r = r | dict(expr=r["front"][0]["expr"])  # the runner adopted our pick and dropped expr; the pick below comes from the front
    assert not (r.get("front") and r.get("status", "ok") == "ok" and not r.get("expr") and not m.endswith("_pick")), (m, s, c, k, "a front but no equation")
    print(m, s, c, k, file=sys.stderr, flush=True) if os.environ.get("V") else None
    out = dict(method=m, suite=s, case=c, seed=k, stored=bool(linreg("v2" if m in ("v2_new", "combined") else m, r)[0] if s == "linreg" else r["exact"]), secs=r.get("secs"), src=w, status=r.get("status", "ok").split(":")[0]); no = dict(strict=False, lenient=False, close=False, nearly=False); LR = s == "linreg"; x = r.get("expr") or ""
    if LR: out |= dict(strict=out["stored"], lenient=out["stored"])
    if s in SR and "solved" in r: out["official"] = bool(r["solved"])
    if LR and not x and out["status"] in ("ok", "empty"): return out | dict(nearly=False if out["stored"] else None)
    if out["status"] != "ok" or not x: return out | (no if not LR else dict(nearly=False))
    X, y, Xc, fc = data(s, c, k); cut = 10 ** 9 if m == "combined" else {"bl-grid": 300}.get(w.split(":")[0], 2000 if m == "gplearn" else 10 ** 9 if w.startswith("grid-bms-c") else 400)
    if m.endswith("_pick") and not r["front"]: out["assumed"] = True
    elif m.endswith("_pick"): import pysr_pick as PP; f = r["front"][PP.pick(X, y, r["front"], "poisson" in m)]; x = f.get("equation") or f["expr"]; out["stored"] = None
    if m == "operon_default": f = min(r["front"], key=lambda f: f["mdl"]); x = f["expr"].replace("^", "**"); out |= dict(stored=None, front=bool(r["front_exact"])) | (dict(official=bool(r["solved_mdl1"])) if s in SR else {})
    if m in ("operon", "operon_600") and r.get("front"): import operon_pick as OP; q = OP.pick(X, y, r["front"]); f = r["front"]; x = f[q["mdl"]]["expr"].replace("^", "**"); out |= dict(stored=f[q["mdl"]].get("exact"), front=bool(r["front_exact"]), front_unscored=q["lost"])
    elif m == "v2_new" and "constants" not in r and r["expr"] or m == "v2" and s in ("new_forms", "fair_term", "random"): x = v2_expr(x, X, y, r["rule_noise"])
    elif len(x) == cut and not m.endswith("_pick"): return out | (dict(nearly=False if out["stored"] else None) if LR else dict(strict=False, lenient=None, close=None, nearly=None))  # text cut at the cap
    if "front_exact" in r: out["front"] = bool(r["front_exact"])
    shift = m.startswith("bms") and not (r.get("fac_fixed") or (s, c.split("|")[0], k) in {("random", "rand_rand", q) for q in (23, 31, 128, 163)})  # BMS: z! was stored as gamma(z)
    p = X.shape[1]; xs = sp.symbols(f"x1:{p + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True}))
    cols = {}
    if s in SR and "model" in r: import srbench as S; cols = dict(zip(map(str, S.load(c, 0, 0)[6]), xs))
    if r.get("x0") == 0: x = re.sub(r"\b[xX](\d+)\b", lambda g: f"x{int(g[1]) + 1}", x)  # inputs numbered from 0
    e = sp.sympify(x, locals={f"x{j + 1}": v for j, v in enumerate(xs)} | {f"X{j + m.startswith('operon')}": v for j, v in enumerate(xs)} | dict(square=lambda a: a ** 2) | ({"gamma": lambda a: sp.gamma(a + 1)} if shift else {}) | cols)
    if not e.free_symbols or e.has(sp.zoo, sp.nan, sp.I): return out | (no if not LR else dict(nearly=False))
    e = e.replace(lambda q: q.is_Pow and q.base.is_Float and q.base > 1e100, lambda q: sp.exp(sp.log(q.base) * q.exp))  # 1.8e308**u overflows in the refit
    e = dust(e, xs, Xc)
    if LR and r.get("front") and m != "pysr": import truths as T; j = judge(e, xs, X, y, T.fun(s, c, k)(X), Xc, fc); out["strict"] = out["lenient"] = bool(j["match"] and not j["junk"])  # our pick from the front, by the linreg rule for every method: exactly the true inputs and product, constants not judged
    if LR: q = grade(e, xs, s, c, k); return out | q | dict(nearly=not out["strict"] and q["values"], by="values" if not out["strict"] and q["values"] else None, expr=str(e)[:300])
    q = judge(e, xs, X, y, truth(s, c, k, X), Xc, fc); strict = bool(q["match"] and not q["junk"] and q["near"]); lenient = q["match"] if not q.get("skipped") else None; h = grade(e, xs, s, c, k)
    return out | q | h | dict(strict=strict, lenient=lenient, nearly=False if strict else True if lenient or h["values"] else None if lenient is None and h["nodes"] <= 2 * h["nodes_truth"] else False, by=None if strict else "form" if lenient else "values" if h["values"] else None, expr=str(e)[:300])
def truth(s, c, k, X):  # noiseless f at the training inputs: the truth is a function of x, so a dense refit is not needed: rebuild it from the generators
    import bench_classic as BC, new_forms as NF, bench_wide as BW, bench_odd as BO, bench_poisson as BP, bench_autofe as BA, data_papers as DP, bench_rand as BR
    if s == "classic": return BC.f_of(c.split("|")[0], X)
    if s == "wide": return BW.T[c.split("|")[0]][0](X)
    if s == "odd": return BO.TRUTHS[c][0](X)
    if s == "poisson": t = BP.T[c.split("|")[0]]; return t[2](X, t[3])
    if s == "new_forms": return NF.NEW[c.split("|")[0]][0](*X.T)
    if s == "nguyen": return DP.gen(c)[1]
    if s in SR: import truths as T; return np.broadcast_to(np.asarray(sp.lambdify(sp.symbols(f"x1:{X.shape[1] + 1}", real=True), T.sym(s, c, k, X.shape[1]), "numpy")(*X.T), float), len(X))
    if s == "fair_term": lo, hi = np.array(BC.T[c][2], float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(lo))); return BC.f_of(c, X) + BC.f_of(c, Z).std() / Z[:, 0].std() * X[:, 0]
    if s == "autofe": return BA.TR[c][0](X)
    return rand_truth(c.split("|")[0], k)
def rand_truth(c, k):  # sim_rand / rand_classic do not return f at X: capture it from the noise step
    import bench_rand as BR; D = (BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k); from sklearn.linear_model import LinearRegression as L; assert D["X"].shape[0]; import inspect
    got = {}; src = inspect.getsource(BR.draw).replace("return dict(X=X,", "return dict(f_train=f, X=X,"); assert "f_train" in src; ns = dict(vars(BR)); exec(src, ns); D2 = ns["draw"](k, "law" if c == "rand_classic" else None); assert np.array_equal(D2["y"], D["y"]); return D2["f_train"]
def linreg(m, r):  # exact = exactly the true inputs, and exactly the true product where there is one; -> exact, regime
    if m == "v2": return bool(r["exact"]), r["case"]
    if "tp" in r and "regime" in r: return bool(r["tp"] == r["k"] and r["fp"] == 0 and r["missed"] == 0 and (r["interaction"] in (None, True) or r["interaction"] == 1.) and not (r["interaction"] is None and "int" in r["regime"])), r["regime"]
    if r.get("status", "ok") != "ok" and "exact" not in r: return False, r.get("case") or r["regime"]
    return bool(r["exact"]), r["case"]
def final(r):  # judged row -> the three columns
    if r["method"].endswith("_pick") and ":grid_pysr_srbench" not in r["src"]: r.pop("official", None)  # the stored check is the default pick's
    if "right" in r: return r
    r = dict(r); s, l, n, v = bool(r.pop("strict")), r.pop("lenient"), r.pop("nearly"), r.get("values"); r.pop("by", None); near = False if s else True if v else None if n is None and v is None else False
    return r | dict(right=s, nearly=near, right_form=False if s or near else None if l is None else bool(l))
def setup(s, m, src):  # "final", or why the column still needs a rerun
    S = src.split(" + "); has_ = lambda *a: any(x in w for w in S for x in a)
    if m == "sissopp" and has_("_rung2"): return "old: rung 2, rerun with the size-based rung"
    if m == "sissopp" and has_("_bic", "blgrid", "bl_ref_classic"): return "old: BIC pick, no sin/cos"
    if m == "gplearn" and (has_("_3dec", "classic_gplearn", "blgrid", "srb_run", "fm_linreg")): return "old: constants stored with 3 decimals"
    if has_("_raw120"): return "old: 120 s of a slower host"
    if m == "bms" and has_("blgrid"): return "old: 120 s, host speed unknown"
    if m == "bms" and has_("grid-bms-c:"): return "old: 120 s of a 1.69x slower host"
    if m == "bms" and has_("srbench:srb_run"): return "old: 120 wall seconds on a host whose speed was not measured"
    if m.startswith("operon") and has_("srbench:", "fm_linreg"): return "old: default pick, no front" if not has_("srb_operon600") else "final"
    if m.startswith("v2") and has_("srbench:"): return "old: earlier code version, equations printed with 6 digits"
    return "final"
def cells(R):
    C = collections.defaultdict(list); out = []; HOST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "host_factor.json")))
    import rand_base as RB; FAM = {(r["suite"], r["seed"]): r["fam"] for r in RB.subset()}; assert collections.Counter(FAM.values()) == dict.fromkeys(RB.FAMS, 17)
    for r in R:
        C[r["suite"] if r["suite"] != "linreg" else "linreg_interaction" if "int" in r["case"] else "linreg_no_interaction", r["method"]].append(r)
        if r["suite"] == "random": C["random_" + FAM[r["case"].split("|")[0], r["seed"]], r["method"]].append(r)
    for (s, m), q in sorted(C.items()):
        assert len({(r["case"], r["seed"]) for r in q}) == len(q), (s, m); src = " + ".join(k for k, _ in collections.Counter(r["src"] for r in q).most_common());  y = lambda k: sum(bool(r.get(k)) for r in q); w = HOST.get(src.split(" + ")[0], HOST.get(src.split(":")[0], dict(host="not measured", host_known=False, host_factor=None))); b, f = src.split(" + ")[0].split(":"); w = w | dict(host="measured, budget scaled") if f != "blgrid" and f"results/{f}_raw120.jsonl" in has(b) else w; full = 30 if s.startswith("linreg") else N.get(s, 17); lim = lambda k: sum(bool(r.get(k)) and (r["secs"] or 0) <= 121 for r in q) if m in ("v2", "v2_new", "combined") else None
        un = lambda k: sum(r[k] is None for r in q); v2 = m in ("v2", "v2_new", "combined"); has_ = lambda k: any(k in r for r in q)
        out.append(dict(suite=s, method=m, n=len(q), n_full=full, complete=len(q) == full, right=y("right"), nearly=y("nearly"), right_form=y("right_form"), nearly_unknown=un("nearly"), right_form_unknown=un("right_form"), right_120s=lim("right"), nearly_120s=lim("nearly"), right_form_120s=lim("right_form"),
                        official=y("official") if has_("official") else None, stored_exact=y("stored"), front_exact=y("front") if has_("front") else None, close_fit=y("close") if s == "nguyen" else None, close_fit_120s=lim("close") if s == "nguyen" else None, pick_assumed=y("assumed") if m.endswith("_pick") else None, copied=y("copied") if m == "v2_new" else None,
                        copied_55_to_120s=sum(bool(r.get("copied")) and 55 < (r["secs"] or 0) <= 121 for r in q) if m == "v2_new" else None, failed=sum(r["status"] not in ("ok", "empty", "constant", "nonpositive") for r in q), source=src, setup=setup(s, m, src), **w) | (dict(can_express_product=m not in ("boom", "susier", "susier_Lp", "susie", "ss")) if s.startswith("linreg") else {}))
    return out
def group(rs): return [dict(id=i, **one(*r)) for i, r in rs]
def refresh():
    subprocess.run(["git", "fetch", "-q", "origin"], check=True); P = f"{ROOT}/results/audit_rows.jsonl"; old = {r["id"]: final(r) for f in (P, f"{P}.part") if os.path.exists(f) for r in map(json.loads, open(f))}
    R = {hashlib.md5(json.dumps(["grades1" + "b" * bool(s == "linreg" and m != "pysr" and r.get("front")), m, s, c, k, r]).encode()).hexdigest()[:12]: (m, s, c, k, r, w) for m, s, c, k, r, w in rows()}; G = collections.defaultdict(list); [G[r[1], r[2], r[3]].append((i, r)) for i, r in R.items() if i not in old]
    print(len(R), "rows,", sum(map(len, G.values())), "to judge", file=sys.stderr, flush=True)
    with multiprocessing.Pool(4) as p, open(f"{P}.part", "a") as o:
        for q in p.imap_unordered(group, G.values()):
            for r in map(final, q): old[r["id"]] = r; print(json.dumps(r), file=o, flush=True)
    A = [old[i] | dict(src=R[i][5]) for i in R]; new = {(r["suite"], r["case"], r["seed"]) for r in A if r["method"] == "v2_new"}; v2 = [r for r in A if r["method"] == "v2" and r["suite"] in GRID and r["suite"] not in SR]; assert {q for q in new if q[0] != "linreg"} <= {(r["suite"], r["case"], r["seed"]) for r in v2}
    A += [r | dict(method="v2_new", copied=True, id=r["id"] + "n") for r in v2 if (r["suite"], r["case"], r["seed"]) not in new]; import rand_base as RB; Q = {(r["suite"], r["seed"]): dict(fam=r["fam"], p=r["p"], N=r["N"]) for r in RB.subset()}; A = [r | Q[r["case"].split("|")[0], r["seed"]] if r["suite"] == "random" else r for r in A]; A = sorted(A, key=lambda r: (r["suite"], r["method"], r["case"], r["seed"])); assert len({r["id"] for r in A}) == len(A); w = lambda f, q: open(f"{ROOT}/results/{f}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in q)); w("audit_cells", cells(A)); w("audit_rows", A); os.remove(f"{P}.part")
if __name__ == "__main__": assert sys.argv[1:] == ["refresh"]; refresh()
