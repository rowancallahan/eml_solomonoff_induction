"""One row per benchmark run -> results/all_runs.csv, results/missing_runs.csv, results/all_runs_real.csv.  usage: python make_all_runs.py  (git fetch first)
Key: (suite, case, seed, method, budget_class). `use` empty = good row; a timeout / oom / nonpositive / crash is a good row (the job ran and the method failed: it counts as wrong).
`budget` is what the runner recorded (v2 ran with 300 s in the `standard` class, packages with 120 s).
Errors (mae, rel_mae = mae / mae of the median(y_train) constant) are joined from origin/grid-mae results/grid_mae.jsonl; blank where that file has not scored this very run."""
import os, re, sys, hashlib, statistics, csv, json, glob, tempfile, functools, subprocess, collections
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"

sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
def J(ref, f): return [json.loads(l) for l in sh("git", "show", f"origin/{ref}:results/{f}").splitlines() if l.strip()]
BR = [b[7:] for b in sh("git", "for-each-ref", "refs/remotes/origin", "--format=%(refname:short)").split()
      if re.match(r"origin/(grid-|random-|additive-regress$|rand-bench-2$)", b) and b != "origin/grid-audit"]
assert not any("holdout" in b for b in BR)
HAVE = collections.defaultdict(list)
for b in BR:
    for f in sh("git", "ls-tree", "-r", "--name-only", f"origin/{b}", "results/").split(): HAVE[f.split("/")[-1]].append(b)
SKIP = r"_(calib|cal|host|mdl1|raw120|3dec|bic|real|p1000)\.jsonl$|^grid_(host|mae|cand|pair|v2pair|final1|aside)"  # calibration, timing, superseded picks, too little time, candidates
OWNER = [(r"grid_bms_", "grid-bms-[abc]"), (r"grid_(boom|lasso|susier)_", "grid-linear"), (r"grid_gplearn_", "grid-operon-gplearn"), (r"grid_operon_random600\.", "random-600$"), (r"grid_operon_random600_b", "random-600-b"), (r"grid_operon_random600_c", "grid-v2-classic"),
         (r"grid_operon_(wide|linreg)", "grid-v2-wide"), (r"grid_operon_", "grid-trig-operon|grid-operon-gplearn"), (r"grid_(sindy|sissopp|autofeat)_", "grid-sisso-sindy-autofeat"), (r"grid_pysr_random600\.", "random-600$"), (r"grid_pysr_random600_b", "random-600-b"),
         (r"grid_pysr_random600_c|grid_v2_classic", "grid-v2-classic"), (r"grid_pysr_", "grid-trig-pysr-[ab]|grid-pysr-[ab]"), (r"grid_v2_random_nomem", "random-nomem"), (r"grid_v2_(wide|linreg|poisson)", "grid-v2-wide"), (r"grid_v2_", "rand-bench-2"), (r"grid_v2new_", "additive-regress"), (r"grid_combined_", "additive-regress")]
here = os.getcwd(); TOOLS = tempfile.mkdtemp(); subprocess.run(f"git archive origin/grid-mae | tar -x -C {TOOLS} && git show origin/grid-audit:operon_pick.py > {TOOLS}/operon_pick.py", shell=True, check=True)
sys.path.insert(0, TOOLS); os.chdir(TOOLS); import grid_mae as G, data_papers, operon_pick as OP; os.chdir(here)
@functools.lru_cache(maxsize=None)
def data(suite, case, seed):
    os.chdir(TOOLS); d = G.data(suite, case, seed); os.chdir(here); return d
def formula_of(x): return x["expr"].replace("^", "**").replace("X", "x")
FILES = []
for f in sorted(HAVE):
    if f.startswith("grid_") and f.endswith(".jsonl") and not re.search(SKIP, f):
        pat = next(o for p, o in OWNER if re.match(p, f)); own = [b for b in HAVE[f] if re.match(pat, b)]
        assert own, (f, pat, HAVE[f]); copies = {b: sh("git", "show", f"origin/{b}:results/{f}") for b in own}
        FILES.append((max(own, key=lambda b: len(copies[b])), f))

# errors are joined on the equation text: grid_mae's md5 = first 12 hex digits of the md5 of the runner's stored expr / model (Operon: of the chosen front member)
md5 = lambda t: hashlib.md5((t or "").encode()).hexdigest()[:12]
GM = J("grid-mae", "grid_mae.jsonl"); MAE = {(r["suite"], r["case"], r["seed"], r["method"], r["md5"], r["src"]): r for r in GM if r["method"] != "tabpfn"}  # tabpfn has no equation; not a CSV method
ANY = {k[:5]: r for k, r in MAE.items() if r["status"] == "ok" and r["md5"] != md5("") and not k[3].startswith("v2")}  # same equation from another copy (not v2: its refit depends on the file's noise)
DROP = ("N05", "N06", "N11", "N18", "N26")
SIZE = dict(classic=240, wide=108, autofe=21, linreg=60, odd=16, poisson=48, nguyen=36, new_forms=210, fair_term=120, random=102, srbench_clean=54, srbench_noise1=54)

def failed(s): return str(s).startswith("crash") or s == "error"
def use(r):
    "why a row is not good ('' = good)"
    m, e, s = r["method"], r["equation"], r["status"]
    if failed(s): return ""
    if m == "v2_473bdb0": return "old code"
    if m == "operon" and not r.get("picked"): return "final pick pending" if r["front"] else "noise sd assumed 1"
    if m == "pysr" and r["suite"] in ("classic", "wide", "autofe", "odd", "poisson", "nguyen") and not r["source"].startswith("grid-trig-pysr-"): return "no sin/cos"
    if s.startswith(("timeout", "oom", "nonpositive")): return ""
    if len(e) in (300, 400): return "equation cut"
    return "" if e else "equation not saved"

METHODS = "v2 final1 pysr operon bms sissopp gplearn sindy autofeat boom susier_Lp lasso".split()
RUNS = []  # (priority, row)
def add(prio, src, mae_src, budget_file, suite, case, seed, method, raw, equation, exact, status, front=False):
    if suite == "new_forms" and case.startswith(DROP): return
    seed = int(seed); assert seed < 900_000
    if suite == "random": case = case.split("|")[0]  # some runners append the noise family
    budget = raw.get("budget"); b = float(budget or 0)
    cls = "no-memory-limit" if budget_file == "nomem" else "1800 s" if b >= 1800 else "600 s" if b >= 600 else "standard"
    r = dict(suite=suite, case=case, seed=seed, method=method, exact="" if exact is None else int(str(exact) == "True"),
             rel_mae_in="", rel_mae_ex="", rel_mse_in="", rel_mse_ex="", mae_in=None, mae_ex=None, md5=md5(raw.get("expr") or raw.get("model")), key=(suite, case, seed, method), mae_src=mae_src,
             secs=raw.get("secs"), budget=budget, host_factor=raw.get("host_factor"), status=str(status or "ok")[:80], source=src, equation=equation or "", front=front, budget_class=cls)
    r["front_exact"] = "" if raw.get("front_exact") is None else int(str(raw["front_exact"]) == "True")
    r["suite"] = dict(srbench0="srbench_clean", srbench1="srbench_noise1").get(suite, suite)
    r["use"] = use(r); RUNS.append((prio, r))
    # BMS stored its fac(z) = z! as gamma(z): write gamma(1 + z) so the CSV equation means what it says (rows already fixed by the runner: fac_fixed, and the three grid_mae names)
    if method == "bms" and not (raw.get("fac_fixed") or (src.split("/")[-1].startswith("grid_bms_random") and case == "rand_rand" and seed in (23, 31, 128, 163))): r["equation"] = r["equation"].replace("gamma(", "gamma(1 + ")

def pick_front(x):  # the last row added: replace the file's formula by operon_pick's (MDL at the estimated noise sd)
    r = RUNS[-1][1]
    if r["case"] != x["case"].split("|")[0] and x["suite"] == "random": return
    if str(r["status"]).startswith(("crash", "timeout", "oom")) or r["suite"].startswith("srbench"): return  # srbench training data is not here: those stay `final pick pending`
    X, y, _ = data(r["suite"], r["case"], r["seed"]); q = x["front"][OP.pick(X, y, x["front"])["mdl"]]; e = formula_of(q)
    r.update(equation=e, md5=md5(q["expr"]), exact="" if q.get("exact") is None else int(str(q["exact"]) == "True"), front=False, picked=True); r["use"] = use(r)
for b, f in FILES:
    def norm(x):  # srbench rows carry other keys: suite `srbench` + noise, or only `problem` (then the file name gives the suite)
        if x.get("suite") == "srbench": x = dict(x, suite={0.0: "srbench0", 0.01: "srbench1"}[float(x["noise"])], case=x["problem"])
        if "suite" not in x:  # srbench-style rows (method `combined`): suite from the file name, the problem is the case
            x = dict(x, suite=re.search(r"_(srbench[01])\.jsonl", f)[1], case=x["problem"], expr=x["equation"], exact=x["solved"])
        return x
    X_ = [norm(x) for x in J(b, f)]
    if f.startswith("grid_pysr_"):  # a rerun with a stored front replaces the older row of the same run (both can be in the file)
        new = {(x["suite"], x["case"], x["seed"], x["method"]) for x in X_ if "front" in x}; X_ = [x for x in X_ if "front" in x or (x["suite"], x["case"], x["seed"], x["method"]) not in new]
        assert len({(x["suite"], x["case"], x["seed"], x["method"]) for x in X_}) == len(X_), (b, f)
    for x in X_:
        m = x["method"]; v2 = m in ("v2", "v2new")  # v2new: graph-v2 variant of additive-regress, its own method name
        add(0, f"{b}:results/{f}", f, "nomem" if "nomem" in f else "", x["suite"], x["case"], x["seed"], m, x, (x.get("key") or x.get("expr")) if v2 else x.get("expr"), x.get("exact"), x.get("status"), "front" in x)
        if m == "operon" and x.get("front") and RUNS: pick_front(x)
for f in sorted(glob.glob("results/grid_gplearn_*.jsonl")):  # gap fills made on this branch (gap_gplearn.py)
    for x in map(json.loads, open(f)):
        add(0, f"report:{f}", None, "", x["suite"], x["case"], x["seed"], x["method"], x, x["expr"], x["exact"], x["status"])
        r = RUNS[-1][1]; r.update(rel_mae_in=x["in_"], rel_mae_ex=x["ex"], mae_in=x.get("mae_in"), mae_ex=x.get("mae_ex"))
        if x.get("differs"): r["use"] = "equation differs from model"
for i in range(4):
    for x in J("bl-grid", f"blgrid_{i}.jsonl"): add(2, f"bl-grid:results/blgrid_{i}.jsonl", "blgrid", "", x["suite"], x["case"], x["seed"], x["method"], x, x["expr"], x["exact"], "ok")
for f in ("bl_ref_classic.jsonl", "bl_ref_classic_sissopp.jsonl"):
    for x in J("bl-ref", f): add(3, f"bl-ref:results/{f}", f, "", "classic", f"{x['target']}|{x['noise']}", x["seed"], x["method"], x, x["expr"], x["recovered"], "ok")
for f, prio in (("srb_run601", 0), ("srb_run600", 1), ("srb_run", 0), ("srb_run1800", 0), ("srb_pysr600", 0)):
    for x in J("srbench", f + ".jsonl"):
        if f == "srb_run" and x["method"] == "bms": continue  # wall-time run, replaced by the 120 reference s rerun below
        m = {"v2b": "v2", "v2": "v2_473bdb0"}.get(x["method"], x["method"]); s = {0.0: "srbench_clean", 0.01: "srbench_noise1"}[float(x["noise"])]
        add(prio, f"srbench:results/{f}.jsonl", None, "", s, x["problem"], x["seed"], m, x, x.get("model"), x.get("solved"), "error" if x.get("error") else "ok")

for x in J("grid-bms-a", "srb_bms120ref.jsonl"):  # its gamma(z + 1) is stored as such (fac_fixed: no rewrite)
    add(0, "grid-bms-a:results/srb_bms120ref.jsonl", "grid_bms_srb120ref.jsonl", "", {0.0: "srbench0", .01: "srbench1"}[float(x["noise"])], x["problem"], x["seed"], "bms", x | dict(fac_fixed=True), x["model"], x["solved"], x.get("status", "ok"))
for x in J("srbench", "srb_final1_600.jsonl"):
    add(0, "srbench:results/srb_final1_600.jsonl", None, "", {0.0: "srbench0", .01: "srbench1"}[float(x["noise"])], x["problem"], x["seed"], "final1", x, x["model"], x["solved"], x["status"])
# judged rows of grid-audit: attached only when the audit judged this very run (same branch:file, same secs). Operon: the audit's pick (operon_pick.py) replaces the file's formula.
# audit method `x_600` = x at 600 s (the source file tells the runs apart); audit suites srbench0 / 1 carry the CSV's names. v2_new (reruns + copies of v2) is not a CSV method.
SRB = dict(srbench0="srbench_clean", srbench1="srbench_noise1")
AUD = {(a["method"].removesuffix("_600"), SRB.get(a["suite"], a["suite"]), a["case"], int(a["seed"]), a["src"]): a for a in J("grid-audit", "audit_rows.jsonl") + J("grid-audit", "audit_srb_final1_600.jsonl")}
# every other cell: grid-mae's own loader (grid_mae.rows(), the source map behind its errors: bl-grid, baselines, main, *_linreg120, srbench ...), only where no good row exists yet
J0 = G.J; G.J = lambda ref, f: J0("origin/grid-mae" if ref == "HEAD" else ref, f)
WHERE = {}
for b in sh("git", "for-each-ref", "refs/remotes/origin", "--format=%(refname:short)").split():
    if "holdout" not in b:
        for f in sh("git", "ls-tree", "--name-only", b, "results/").split():
            f = f.split("/")[-1]; WHERE.setdefault(f.replace("_nofront", ""), []).append(b[7:])
PREF = ("bl-grid", "baselines", "bl-bms", "bl-ref", "main")
def where(src):
    if src == "blgrid": return "bl-grid:blgrid"
    f = "fm_bms_classic.jsonl" if src == "fm_bms" else src
    if f not in WHERE: return "srbench:" + src
    return f"{next((b for b in PREF if b in WHERE[f]), WHERE[f][0])}:results/{f}"
good = {(*r["key"][:3], r["method"]) for _, r in RUNS if not r["use"]}
ERR = collections.defaultdict(list)
for r in GM:
    if r["method"] == "operon": ERR[r["suite"], r["case"], r["seed"], r["src"]].append(r["md5"])
for x in G.rows():
    k = (x["suite"], x["case"], x["seed"], x["method"])
    stem = where(x["src"]).replace(":results/", ":").removesuffix(".jsonl")
    if x["method"] == "final1" or x["src"] == "grid_bms_srb120ref.jsonl" or x["method"] not in METHODS or k in good and (x["method"], SRB.get(x["suite"], x["suite"]), x["case"], x["seed"], stem) not in AUD: continue
    e, h = x["expr"], x["md5"]
    if e == "front":  # Operon: the pick grid-mae scored, found in the front by its md5 (no training data needed)
        hit = [m for m in x["front"] if md5(m["expr"]) in ERR[x["suite"], x["case"], x["seed"], x["src"]]]
        if not hit: continue
        e, h = formula_of(hit[0]), md5(hit[0]["expr"]); x = x | dict(exact=hit[0].get("exact"))
    cut = len(e) >= x["cap"]
    if x["x0"] in ("x0", "X0"): e = re.sub(r"\b[xX](\d+)\b", lambda m: f"x{int(m[1]) + 1}", e)  # the CSV counts inputs from x1
    raw = dict(secs=x["secs"], budget=x["budget"], expr=x["expr"])
    n = len(RUNS); add(1, where(x["src"]), x["src"], "", x["suite"], x["case"], x["seed"], x["method"], raw, e, x["exact"], x["status"])
    if len(RUNS) == n: continue
    r = RUNS[-1][1]; r["md5"] = h
    if cut and not str(x["status"]).startswith(("timeout", "oom", "nonpositive")): r["use"] = "equation cut"
    if x["method"] == "operon": r["use"] = "" if r["equation"] or failed(r["status"]) else "equation not saved"  # already the fair pick
    if x["method"] == "pysr" and r["use"] == "no sin/cos": r["use"] = ""  # grid-mae files old runs as pysr_old: these are not
    if x["method"] == "bms" and not x.get("shift", True): r["equation"] = e
# final1 (our final version): only from search-additive, only once every shard 0..6 is complete (a shard may be split into _Nb, _Nc .. files). `eq` is the equation, `eq_ic` a second pick (column equation_ic)
F1 = collections.defaultdict(list)
for f in sh("git", "ls-tree", "--name-only", "origin/search-additive", "results/").split():
    m = re.search(r"grid_final1_all_(\d)[a-z]?\.jsonl$", f)
    if m: F1[int(m[1])] += [(f.split("/")[-1], x) for x in J("search-additive", f.split("/")[-1])]
size = [len(F1[i]) for i in range(7)]
if max(size) - min(size) <= 1:
    for f, x in (p for i in range(7) for p in F1[i]):
        if int(x["seed"]) >= 900_000: continue  # reserved seeds (the 96 `breadth` rows): not used here
        suite, case = x["suite"], x["case"]
        if suite == "srbench": case, noise = case.split("@"); suite = {0.0: "srbench0", 0.01: "srbench1"}[float(noise)]
        n = len(RUNS); add(1, f"search-additive:results/{f}", "grid_final1_all", "", suite, case, x["seed"], "final1", x | dict(expr=x.get("eq"), budget=x["budget"]), x.get("eq"), x.get("exact"), x.get("status", "ok"))
        if len(RUNS) > n: RUNS[-1][1]["equation_ic"] = x.get("eq_ic") or ""
else: print("final1 not complete: shard sizes", size)
for _, r in RUNS:  # join the errors (rows made on this branch already carry their own)
    if r["source"].startswith("report:"): continue
    k = (*r["key"], r["md5"]); q = MAE.get((*k, r["mae_src"])) or ANY.get(k)
    if not q: continue
    ok = q["status"] == "ok"  # mse_* is already MSE / MSE of the training median (1 for a failed run)
    r.update(rel_mae_in=q["in_"], rel_mae_ex=q["ex"], rel_mse_in=q.get("mse_in"), rel_mse_ex=q.get("mse_ex"), mae_in=q["mae_in"] if ok else None, mae_ex=q["mae_ex"] if ok else None)
for _, r in RUNS:
    if r["method"] != "final1" or r["rel_mae_in"] != "" or r["use"] or r["suite"].startswith("srbench") or r["suite"] not in G.SIZE: continue
    X, y, pts = data(r["suite"], r["case"], r["seed"]); med = statistics.median(y)
    if failed(r["status"]) or r["status"].startswith(("timeout", "oom", "nonpositive")): r.update(rel_mae_in=1, rel_mae_ex=1, rel_mse_in=1, rel_mse_ex=1); continue
    fn = G.formula(r["equation"], "x1")
    for k, p in zip(("in", "ex"), pts):
        if p is None: continue
        Z, t = p; q = fn(Z); ok = bool(abs(q).max() < float("inf")); mae = float(abs(q - t).mean()) if ok else None
        r.update({f"mae_{k}": mae, f"rel_mae_{k}": mae / float(abs(t - med).mean()) if ok else 1, f"rel_mse_{k}": float(((q - t) ** 2).mean() / ((med - t) ** 2).mean()) if ok else 1})
# check of the join: keep errors only if this row's own formula gives that MAE (v2 rows: structure only; final1: `eq` is printed to 6 digits, checked from key + constants in check_all_runs.py; srbench: data not here)
STALE = []
for _, r in RUNS:
    if r["mae_in"] is None or r["method"].startswith("v2") or r["method"] == "final1" or r["suite"].startswith("srbench") or r["source"].startswith("report:"): continue
    _, _, pts = data(r["suite"], r["case"], r["seed"]); mae = abs(G.formula(r["equation"], "x1")(pts[0][0]) - pts[0][1]).mean()
    if not abs(mae - r["mae_in"]) <= 1e-6 * r["mae_in"] + 1e-12:
        STALE.append(r["method"]); r.update(rel_mae_in="", rel_mae_ex="", rel_mse_in="", rel_mse_ex="", mae_in=None, mae_ex=None)
print("stale errors dropped:", collections.Counter(STALE))
# suite p1000 (20 sets, tools_speed/p1000.py of branch speed; own file layout): rel_mae / rel_mse are stored by the runner, relative to the training median; included once all 60 baseline rows exist
def p1000(src, x, method, expr, exact, mae, mse, budget, front_exact=None):
    assert x["seed"] < 900_000; e = expr or ""
    r = dict(suite="p1000", case=f"k{x['k']}|{x['n']}", seed=x["seed"], method=method, budget_class="600 s", exact=int(exact), front_exact="" if front_exact is None else int(front_exact), rel_mae_in=mae, rel_mae_ex="", rel_mse_in=mse,
             rel_mse_ex="", mae_in=None, mae_ex=None, secs=x["secs"], budget=budget, host_factor=x.get("host_factor"), status="ok", source=src, equation=e, use="equation cut" if len(e) in (300, 400) else "" if e else "equation not saved")
    RUNS.append((0, r))
P = J("grid-trig-pysr-a", "grid_pysr_p1000.jsonl")
if len(P) == 60:
    for x in P:
        src = "grid-trig-pysr-a:results/grid_pysr_p1000.jsonl"; m = x["method"]
        p1000(src, x, m, x["expr"], x["exact"], x["mae"], x["mse"], x.get("budget"), x.get("front_exact"))  # pysr: PySR's own pick
        if "expr_pick" in x: p1000(src, x, m + "_pick", x["expr_pick"], x["exact_pick"], x["mae_pick"], x["mse_pick"], x["budget"], x.get("front_exact"))  # pysr_pick.py on the stored front
    for m, f in (("synthesis", "p1000_synthesis_f258d6a.jsonl"), ("combined", "p1000_combined_d0c08b9.jsonl")):
        Q = J("speed", f"speed/bigp/{f}"); assert len(Q) == 20
        for x in Q: p1000(f"speed:results/speed/bigp/{f}", x, m, x["key"], x["exact"], x["mae"], x["mse"], x["ref"])
else: print("p1000 not complete:", len(P), "of 60")
# suite newlaw360 (grid-audit, graded once): errors are against the noiseless law, capped at 1 (not the grid's normalisation, so only rel_* are filled); truths in results/newlaw360_truths.csv
NAME = dict(ours="final_a331ec8")  # the frozen version of that test; not the grid's final1
NL = J("grid-audit", "new_law_grades.jsonl"); T = {m["seed"]: m for m in json.loads(sh("git", "show", "origin/grid-audit:data_new_laws/block_truths.json"))}
assert len(NL) == 2520 and sorted(T) == list(range(850_000, 850_360))
for x in NL:
    RUNS.append((0, dict(suite="newlaw360", case=x["key"], seed=x["seed"], method=NAME.get(x["arm"], x["arm"]), budget_class="standard", exact="", right=int(x["right"]), right_form=int(x["strict"] and not x["right"]),
        rel_mae_in=x["mae_in"], rel_mae_ex=x["mae_ex"], rel_mse_in=x["mse_in"], rel_mse_ex=x["mse_ex"], mae_in=None, mae_ex=None, secs=x["secs"], budget=120, status=x["status"], source="grid-audit:results/new_law_grades.jsonl", equation=x.get("expr", ""), use="")))
with open("results/newlaw360_truths.csv", "w", newline="") as f: csv.writer(f, lineterminator="\n").writerows([("seed", "case", "truth")] + [(s, T[s]["key"], T[s]["truth"]) for s in sorted(T)])
STEM = {(*k[:4], k[4].split(":", 1)[1]): a for k, a in AUD.items()}  # one file copied between branches: same stem, same secs
for _, r in RUNS:
    branch, f = r["source"].split(":", 1); stem = f.removeprefix("results/").removesuffix(".jsonl")
    src = "bl-grid:blgrid" if branch == "bl-grid" and "blgrid" in stem else f"{branch}:{stem}"
    k = (r["method"], r["suite"], r["case"], r["seed"]); a = AUD.get((*k, src)) or STEM.get((*k, stem))
    if not a or a["secs"] != r["secs"]: continue
    for k in ("right", "nearly", "right_form", "official", "close"): r[k] = "" if a.get(k) is None else int(a[k])  # the auditor's grades; right / nearly / right_form are disjoint; '' = not graded
# final1 is graded in audit_newgrid.jsonl (arm `ours` = eq, `side_ic` = eq_ic; its method field says `combined`, our method family)
NG = {(a["arm"], SRB.get(a["suite"], a["suite"]), a["case"], int(a["seed"])): a for a in J("grid-audit", "audit_newgrid.jsonl")}
for _, r in RUNS:
    if r["method"] != "final1" or not r["source"].startswith("search-additive:"): continue
    a = NG.get(("ours", r["suite"], r["case"], r["seed"]))
    if a:
        assert a["secs"] == r["secs"], (r["suite"], r["case"], r["seed"], a["secs"], r["secs"])
        for k in ("right", "nearly", "right_form", "official", "close"): r[k] = "" if a.get(k) is None else int(a[k])
        q = NG[("side_ic", r["suite"], r["case"], r["seed"])]; r["right_ic"] = "" if q["right"] is None else int(q["right"])
# Operon on SRBench: the declared pick's grade is in audit_operon_srb(600).jsonl
for f, cls in (("audit_operon_srb.jsonl", "standard"), ("audit_operon_srb600.jsonl", "600 s")):
    O = {(SRB[a["suite"]], a["problem"]): a for a in J("grid-audit", f)}
    for _, r in RUNS:
        a = O.get((r["suite"], r["case"])) if r["method"] == "operon" and r["budget_class"] == cls and not r["use"] else None
        if a and r.get("right", "") == "" and a["pick_right"] is not None: r["right"] = int(a["pick_right"])
for _, r in RUNS:  # a job that ran and failed is wrong, not left out
    if failed(r["status"]): assert r.get("right", "") in ("", 0), r; r.update(right=0, exact=0, official=0 if r["suite"].startswith("srbench") else r.get("official", ""))
    elif r["status"] != "ok" and not r["equation"] and r.get("right", "") == "": r["right"] = 0
best = {}
for prio, r in sorted(RUNS, key=lambda t: (bool(t[1]["use"]), failed(t[1]["status"]), t[1].get("right", "") == "", t[0])):  # a good row, then the run the auditor graded
    best.setdefault((r["suite"], r["case"], r["seed"], r["method"], r["budget_class"]), r)
ROWS = [best[k] for k in sorted(best)]
# two BMS equations our adapter read wrongly (synthesis); the auditor noted them and left the tables as they are, so they are only marked
BAD = [x for x in J("synthesis", "bms_reader_corrections.jsonl") if x["changes"]]; assert len(BAD) == 2
for x in BAD:
    q = [r for r in ROWS if (r["method"], r["suite"], r["case"], r["seed"]) == ("bms", SRB.get(x["suite"], x["suite"]), x["case"], x["seed"]) and r["source"].endswith(f"/{x['src']}.jsonl")]
    assert len(q) == 1, (x["src"], x["case"], len(q)); q[0]["status"] = "ok; bms reading fault, correction not applied"
TEST = {n for v in json.loads(sh("git", "show", "origin/grid-audit:data/real_split.json"))["TEST"].values() for n in v}
assert not TEST & {r["case"] for r in ROWS} and not any(810_000 <= r["seed"] < 850_000 or r["seed"] >= 860_000 for r in ROWS)
COLS = "suite case seed method budget_class right nearly right_form official exact_runner right_ic close front_exact rel_mae_in rel_mae_ex rel_mse_in rel_mse_ex mae_in mae_ex secs budget host_factor status use source equation equation_ic".split()
def write(path, cols, rows):
    w = csv.DictWriter(open(path, "w", newline=""), cols, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(rows)
assert len({(r["suite"], r["case"], r["seed"], r["method"], r["budget_class"]) for r in ROWS}) == len(ROWS)
for r in ROWS: r["exact_runner"] = r["exact"]
write("results/all_runs.csv", COLS, ROWS)

# the full grid = the (case, seed) pairs v2 was asked to run
GRID = {s: {(r["case"], r["seed"]) for r in ROWS if r["suite"] == s and r["method"] == "v2" and r["budget_class"] == "standard"} for s in SIZE}
assert {s: len(v) for s, v in GRID.items()} == SIZE, {s: len(v) for s, v in GRID.items()}
good = {(r["suite"], r["case"], r["seed"], r["method"]) for r in ROWS if not r["use"]}
MISS = [dict(suite=s, case=c, seed=k, method=m) for s in SIZE for c, k in sorted(GRID[s]) for m in METHODS if (s, c, k, m) not in good]
write("results/missing_runs.csv", "suite case seed method".split(), MISS)

real = sh("git", "ls-tree", "--name-only", "origin/grid-mae", "results/grid_mae_real.jsonl").strip()
R = J("grid-mae", "grid_mae_real.jsonl") if real else []
def real_row(x):
    side = dict(**{"in": "in"}, ex="ex")[x["split"]]; e = x.get("equation") or ""; st = x["status"]; m = x["method"]
    why = "noise sd assumed 1" if m == "operon" and "bic" not in str(x).lower() else "final pick pending" if m == "operon" else "" if st.startswith("crash") else "equation cut" if len(e) in (300, 400) else ""
    return {"suite": "real", "case": x["dataset"], "seed": x.get("seed", 0), "method": m, "budget_class": "standard" if float(x["budget"]) < 600 else "600 s", "split": side, f"rel_mae_{side}": x.get("score"), f"mae_{side}": x.get("mae"),
            "secs": x.get("secs"), "budget": x["budget"], "host_factor": x.get("host_factor"), "status": st[:80], "use": why, "source": "grid-mae:results/grid_mae_real.jsonl", "equation": e}
RR = [real_row(x) for x in R]; key = lambda r: (r["case"], r["seed"], r["method"], r["budget_class"], r["split"]); assert len({key(r) for r in RR}) == len(RR)
RC = [c for c in COLS if c not in "right nearly right_form official right_ic close front_exact exact_runner".split()]
write("results/all_runs_real.csv", RC[:5] + ["split"] + RC[5:], sorted(RR, key=key))

have = collections.Counter((r["method"], r["suite"]) for r in ROWS if (r["suite"], r["case"], r["seed"], r["method"]) in good and r["budget_class"] == "standard" and (r["case"], r["seed"]) in GRID.get(r["suite"], ()))
table = ["| method | " + " | ".join(f"{s} ({n})" for s, n in SIZE.items()) + " |", "|" + "---|" * (len(SIZE) + 1)] + \
        ["| " + m + " | " + " | ".join(str(have[m, s]) for s in SIZE) + " |" for m in METHODS]
open("results/coverage.md", "w").write("Good standard-budget rows per method and suite (suite size in brackets).\n\n" + "\n".join(table) + "\n")
print("\n".join(table))
print(len(ROWS), "rows;", sum(not r["use"] for r in ROWS), "good;", sum(not r["use"] and r["mae_in"] is not None for r in ROWS), "good with MAE;", len(MISS), "missing; real rows", len(R))
print(collections.Counter(r["use"] for r in ROWS))

# the auditor's strict grade, the leading count: right / suite size at the standard budget; crash / timeout / oom are wrong; only rows that never ran are left out
def cell(m, s):
    q = [r for r in ROWS if (r["method"], r["suite"], r["budget_class"]) == (m, s, "standard") and (r["case"], r["seed"]) in GRID[s]]; g = [r["right"] for r in q if not r["use"] and r.get("right", "") != ""]; n = len(q); N = SIZE[s]; u = n - len(g)
    assert n <= N, (m, s, n)
    if not n: return ""
    return (f"{sum(g)}/{len(g)}" if g else "-") + (f" ({n} of {N} run)" if n < N else "") + (f" ({u} not graded)" if u else "")
C = {(m, s): cell(m, s) for m in METHODS for s in SIZE}
ms = [m for m in METHODS if any(C[m, s] for s in SIZE)]
open("results/right.md", "w").write("Right by the auditor (grid-audit, strict), standard budget. A crash, timeout or out-of-memory counts as wrong. `n of N run`: the other jobs never ran. `not graded`: ran, no grade for this run (left out of the fraction). "
    "The runners' own verdict is `exact_runner` in all_runs.csv and is not comparable between packages.\n\n"
    + "| method | " + " | ".join(SIZE) + " |\n|" + "---|" * (len(SIZE) + 1) + "\n" + "".join("| " + m + " | " + " | ".join(C[m, s] for s in SIZE) + " |\n" for m in ms))
Q = collections.defaultdict(list)
for r in ROWS:
    if r["suite"] == "newlaw360": Q[r["method"]].append(r["right"])
assert len(Q) == 7 and all(len(v) == 360 for v in Q.values())
open("results/right.md", "a").write("\nnewlaw360 (360 random laws with an added linear term, graded once; a separate test, not pooled):\n\n| method | right |\n|---|---|\n" + "".join(f"| {m} | {sum(v)}/360 |\n" for m, v in Q.items()))
