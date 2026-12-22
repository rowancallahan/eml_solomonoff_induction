"""Combined report. Re-run: python make_report.py  (fetches every branch, reads results/*.jsonl, writes figures/ + notes/SUMMARY.md)."""
import json, re, subprocess, collections, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BRANCHES = "main baselines bl-tabpfn bl-chronos bl-bms bl-sr autofe calibration graph-ablation graph-svi graph-linear graph-model bl-ref poisson srbench grammar-ablation graph-v2".split()
COLS = dict(v2="graph-v2", v2b="graph-v2\nfbadc8b\n(srbench)", old="old graph", macro="macro\ngrammar", wide="pure-EML\nwide", operon="Operon", bms="BMS", sisso="SISSO",
            autofeat="autofeat", sindy="SINDy", gplearn="gplearn", lasso="lasso", lasso_stab="stability\nlasso", susie="SuSiE", ss="spike-slab", susie_pairs="SuSiE\npairs", pysr="PySR\n[ref pkg]", sissopp="SISSO++\n[ref pkg]", susier="susieR L=10\n[ref pkg]", susier_Lp="susieR L=p/10\n[ref pkg]", susier_pairs="susieR+pairs\n[ref pkg]", boom="BoomSpikeSlab\n[ref pkg]", pysr_pois="PySR\n(Poisson)", skl="sklearn\nPoisson", glm_pairs="GLM +\npairs",
            **{f"g_{v}": f"gram:{v}" for v in "base eml flat pure pure0 std noconst".split()})
VARIANTS = [m for m in COLS if m.startswith("g_")]; REF = ["pysr", "sissopp", "susier", "susier_Lp", "susier_pairs", "boom"]  # other baseline columns are our ports (fm_*.py / classic_*.py)
SUITES = ["classic", "wide", "autofe", "linreg", "single", "ode", "srbench", "odd", "poisson", "nguyen", "sindy-rhs", "N3finemap"]
sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout

subprocess.run(["git", "fetch", "origin"], check=True, capture_output=True)
FILES = {}  # filename -> {branch: text}; later branches in BRANCHES override earlier ones
for b in BRANCHES:
    for f in sh("git", "ls-tree", "-r", "--name-only", f"origin/{b}", "results/").split():
        if f.endswith(".jsonl"): FILES.setdefault(f.split("/")[-1], {})[b] = sh("git", "show", f"origin/{b}:{f}")
def rows(name, prefer=None):
    d = FILES.get(name, {}); t = d[prefer] if prefer in d else (d[[b for b in BRANCHES if b in d][-1]] if d else "")
    return [json.loads(l) for l in t.splitlines() if l.strip()]

J = lambda b, f: [json.loads(l) for l in sh("git", "show", f"origin/{b}:results/{f}").splitlines() if l.strip()]
def ode_case(t, seen={}):  # 'System: dx/dt = ...' -> 'System|k' (k = order of appearance within the system), matching bl-grid case names
    sysn = t.split(":")[0]; seen.setdefault(sysn, []); seen[sysn].append(t) if t not in seen[sysn] else None; return f"{sysn}|{seen[sysn].index(t)}"
R = []  # (suite, case, method, recovered, secs)
add = lambda s, c, m, rec, secs: R.append((s, c, m, float(rec), np.nan if secs is None else secs))
for r in rows("unified_classic.jsonl", "graph-model"): add("classic", r["target"], "old", r["recovered"], r["secs"])
for r in rows("unified_wide.jsonl", "graph-model"): add("wide", r["target"], "old", r["recovered"], r["secs"])
for r in rows("unified_autofe.jsonl", "graph-model"): add("autofe", r["target"], "old", r["recovered"], r["secs"])
for r in rows("unified_single.jsonl", "graph-model"): add("single", r["target"], "old", r["recovered"], r["secs"])
for r in rows("unified_ode.jsonl", "graph-model"): add("ode", ode_case(r["target"]), "old", r["recovered"], r["secs"])
for m in ["macro", "wide", "sindy", "gplearn"]:
    for r in rows(f"classic_{m}.jsonl", "main"): add("classic", r["target"], m, r["recovered"], r["secs"])
for r in rows("wide_enum.jsonl"): add("wide", r["target"], "wide", r["recovered"], r["secs"])
for r in rows("fm_classic.jsonl", "baselines"): add("classic", r["target"], r["method"], r["recovered"], r["secs"])
for f in ["fm_autofe.jsonl", "fm_autofe_af.jsonl"]:
    for r in rows(f, "baselines"):
        if (r["p"], r["N"], r["snr"]) == (5, 1000, 10): add("autofe", r["truth"], r["method"], r["exact"], r["secs"])  # same setting as unified_autofe
for t in "linear lin_ln lin_exp lin_x1x2 lin_x3_x4 gravity control single-exp single-exp-sat poisson-size".split():
    for r in [r for r in rows(f"autofe_{t}.jsonl", "autofe") if (r["p"], r["N"], r["snr"]) == (5, 1000, 10)]:
        for k, m in [("lasso", "lasso"), ("stlsq", "sindy")]: add("autofe", r["truth"], m, r[k]["exact"], r[k].get("secs", np.nan))
for r in rows("fm_linreg.jsonl", "baselines"):
    add("linreg", r["regime"], {"enet": "enet"}.get(r["method"], r["method"]), r["tp"] == r["k"] and r["fp"] == 0 and r["missed"] == 0, r["secs"])
for r in ([] if "v2_linreg.jsonl" in FILES else rows("linreg_ours.jsonl", "graph-linear")):  # graph-linear sampler (spike-and-slab on leaves), only p = 100/500/1000 regimes
    add("linreg", r["regime"], "v2", r["recovered"], r["wall"])
for f in sorted(FILES):
    if f.startswith("srb_run"):
        for r in rows(f): add("srbench", r["problem"], r["method"], bool(r["solved"]), r["secs"])  # no verdict (crash / timeout) = not solved
for f in ["bl_ref_classic.jsonl", "bl_ref_classic_sissopp.jsonl"]:
    for r in {(r["target"], r["noise"], r["seed"]): r for r in rows(f, "bl-ref")}.values(): add("classic", r["target"], r["method"], r["recovered"], r["secs"])
for f in ["bl_ref_linreg_a.jsonl", "bl_ref_linreg_b.jsonl", "bl_ref_linreg_c.jsonl"]:
    for r in rows(f, "bl-ref"): add("linreg", r["regime"], r["method"], r["tp"] == r["k"] and r["fp"] == 0 and r["missed"] == 0, r["secs"])
for f in sorted(FILES):
    if f.startswith("gram_"):
        for r in rows(f): add(r["suite"], r["target"], "g_" + r["variant"], r["recovered"], r["secs"])
for r in ([] if "v2_odd.jsonl" in FILES else rows("fm_tabpfn_odd_v2.jsonl", "bl-tabpfn")): add("odd", r["target"], "v2", r["recovered_v2"], r["secs_v2"])
for r in rows("fm_tabpfn_odd.jsonl", "bl-tabpfn"): add("odd", r["target"], "lasso", r["recovered_lasso"], r["secs_lasso"])
for r in rows("v2_poisson.jsonl", "graph-v2"): add("poisson", r["truth"], "v2", r["eml_ok"], r["eml_secs"])  # same code version as every other v2 suite
PB = lambda f: J("paper-benchmarks", f)  # paper-benchmarks: Nguyen (numeric criterion for every method), SINDy right-hand sides, N3finemapping
for f_, m in [("paper_nguyen_v2", "v2"), ("paper_nguyen_pysr", "pysr"), ("paper_nguyen_operon30mse", "operon"), ("paper_nguyen_gplearn", "gplearn")]:
    for r in PB(f_ + ".jsonl"): add("nguyen", r["target"], m, r["numeric_ok"] if m == "v2" else r["recovered"], r["secs"])
for r in PB("paper_sindy.jsonl"): add("sindy-rhs", r["target"], "v2", r["numeric_ok"], r["secs"])
for r in PB("paper_susie.jsonl"):
    if r["method"] in ("v2", "susier", "boom"): add("N3finemap", f"trait {r['trait']}", r["method"], r["exact"], r["secs"])
BG = []  # bl-grid (branch bl-grid): reference/port baselines on wide / single / ode / autofe / odd / poisson
for i in range(4):
    for r in J("bl-grid", f"blgrid_{i}.jsonl"):
        c = r["case"].split("|")[0] if r["suite"] in ("wide", "poisson") else r["case"]; BG.append((r["suite"], c, r["method"], float(r["exact"]), r["secs"]))
R = [x for x in R if (x[0], x[2]) not in {(b[0], b[2]) for b in BG}] + BG  # bl-grid supersedes older rows of the same method on a suite
V2 = {}
for f in sorted(FILES):
    if f.startswith("v2_") and not re.search(r"_[0-9a-f]{7}\.jsonl$", f):
        for r in rows(f):
            if "recovered" in r and r.get("suite") in SUITES: add(r["suite"], ode_case(r["target"]) if r["suite"] == "ode" else r.get("target") or r["regime"], "v2", r["recovered"], r["secs"])
R = [x for x in R if x[2] not in ("enet", "ols_oracle", "lasso_1se")]  # not requested columns
assert all(x[2] in COLS for x in R), {x[2] for x in R if x[2] not in COLS}

cell = collections.defaultdict(list); secs = collections.defaultdict(list)
for s, c, m, rec, t in R: cell[s, c, m].append(rec); secs[s, m].append(t)
cases = {s: sorted({c for (ss, c, m) in cell if ss == s}) for s in SUITES}
ms = list(COLS); OOM = {("autofe", "macro"), ("odd", "macro")}  # macro grammar ran out of memory on these suites (bl-grid), shown as OOM, not 0
rowlist = [(s, c) for s in SUITES for c in cases[s]]
H = np.array([[np.mean(cell[s, c, m]) if (s, c, m) in cell else np.nan for m in ms] for s, c in rowlist])
N = np.array([[len(cell[s, c, m]) if (s, c, m) in cell else 0 for m in ms] for s, c in rowlist])

# 1. heatmap
open('figures/unified_recovery_cells.jsonl','w').write(''.join(json.dumps(dict(suite=s,case=c,method=m,rec=sum(v),n=len(v)))+'\n' for (s,c,m),v in sorted(cell.items())))
fig, ax = plt.subplots(figsize=(9, 0.19 * len(rowlist) + 3)); im = ax.imshow(H, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(rowlist)):
    for j in range(len(ms)):
        if (rowlist[i][0], ms[j]) in OOM: ax.text(j, i, "OOM", ha="center", va="center", fontsize=5, color="red")
        if np.isfinite(H[i, j]): ax.text(j, i, f"{round(H[i, j] * N[i, j])}/{N[i, j]}", ha="center", va="center", fontsize=6, color="white" if H[i, j] > .6 else "black")
bounds = np.cumsum([len(cases[s]) for s in SUITES])
for b in bounds[:-1]: ax.axhline(b - .5, color="k", lw=1)
ax.set_yticks(range(len(rowlist)), [f"[{s}] {c}"[:48] for s, c in rowlist], fontsize=6)
ax.set_xticks(range(len(ms)), COLS.values(), fontsize=7); ax.xaxis.tick_top()
ax.set_title("Exact recovery per equation / case (blank = not run)", fontsize=9, y=1.04); fig.colorbar(im, shrink=.3, label="fraction recovered")
fig.tight_layout(); fig.savefig("figures/unified_recovery.png", dpi=130); plt.close(fig)

# 2./3. tables
def md(head, rws): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rws])
def tot(s, m):
    v = [x for (ss, c, mm), xs in cell.items() if ss == s and mm == m for x in xs]; return (sum(v), len(v)) if v else None
names = [m.replace("\n", " ") for m in COLS.values()]
t_rec = md(["suite"] + names, [[s] + [("%d/%d" % tot(s, m)) if tot(s, m) else "OOM" if (s, m) in OOM else "" for m in ms] for s in SUITES])
t_sec = md(["suite (median s/run)"] + names, [[s] + [f"{np.nanmedian(secs[s, m]):.1f}" if secs[s, m] else "" for m in ms] for s in SUITES])

# 4. calibration
C = rows("calib_const.jsonl"); g = collections.defaultdict(list)
for r in C: g[r["kind"], r["method"]].append((r["c90"], r["c95"], r["width_ratio"] if "width_ratio" in r else np.nan))
t_cal = md(["target", "method", "n cells", "mean 90% cov", "mean 95% cov", "frac cells < 0.85 @90%"],
           [[k, m, len(v), f"{np.mean([a for a, _, _ in v]):.3f}", f"{np.mean([b for _, b, _ in v]):.3f}", f"{np.mean([a < .85 for a, _, _ in v]):.2f}"] for (k, m), v in sorted(g.items())])
CL = rows("calib_linear.jsonl")
# 5. summary
def best_other(s):
    o = [(tot(s, m), m) for m in ms if m not in ("v2", "old", *VARIANTS) and tot(s, m)]; return max(o, key=lambda x: x[0][0] / x[0][1]) if o else None
def frac(s, m): t = tot(s, m); return t[0] / t[1] if t else None
sym = []
for s in SUITES:
    b = best_other(s); fo, fv = frac(s, "old"), frac(s, "v2")
    sym.append(f"- **{s}**: old graph {'%d/%d' % tot(s, 'old') if fo is not None else 'n/a'}; graph-v2 {'%d/%d' % tot(s, 'v2') if fv is not None else 'not yet pushed'}; best baseline "
               + (f"{b[1]} {b[0][0]}/{b[0][1]}" if b else "n/a") + (" **(baseline ahead of graph-v2)**" if b and fv is not None and b[0][0] / b[0][1] > fv else ""))
lap = [r for r in C if r["method"] == "laplace"]
cal_p = np.mean([r["c90"] for r in lap if r["kind"] == "pred"]) if lap else np.nan; cal_c = np.mean([r["c90"] for r in lap if r["kind"] == "par"]) if lap else np.nan
bad = np.mean([r["c90"] < .85 for r in lap if r["kind"] == "par"]) if lap else np.nan
nq = np.nanmedian(secs["classic", "old"]) if secs["classic", "old"] else np.nan
nk = {m: np.nanmedian(secs["classic", m]) for m in ("sindy", "macro", "operon", "sisso", "bms") if secs["classic", m]}
def avg_len(m): return None
# where we lose: cells where a baseline beats graph-v2 (same suite+case, both run)
lose = []
for s_, c_ in rowlist:
    if (s_, c_, "v2") in cell:
        fv = np.mean(cell[s_, c_, "v2"]); b = [(np.mean(cell[s_, c_, m]), m) for m in ms if m not in ("v2", "old", *VARIANTS) and (s_, c_, m) in cell]
        if b and max(b)[0] > fv: lose.append([s_, c_[:50], f"{fv:.2f}", f"{max(b)[0]:.2f}", max(b)[1]])
t_lose = md(["suite", "case", "v2", "best baseline", "which"], lose) if lose else "none"
# accuracy: TabPFN prediction-only baseline, extrapolation (train on lower 70% of box, test on upper 30%)
def med(rs, k): v = [r[k] for r in rs if k in r]; return f"{np.median(v):.3f}"
K = lambda r: (r["target"], r["seed"])
tp, mt, tv = [{K(r): r for r in rows(f, "bl-tabpfn")} for f in ("fm_tabpfn_classic.jsonl", "fm_tabpfn_macro_train.jsonl", "fm_tabpfn_classic_v2.jsonl")]
assert len(tp) == len(mt) == len(tv) == 120 and set(tp) == set(mt) == set(tv)  # same runs in all three files
def acc_rows(keys):
    A, B, C = [[d[k] for k in keys] for d in (tp, mt, tv)]
    return [["TabPFN v2", med(A, "nrmse_in_tabpfn"), med(A, "nrmse_ext_tabpfn")],
            ["macro grammar, structure chosen on full box (optimistic)", med(A, "nrmse_in_ours"), med(A, "nrmse_ext_ours")],
            ["macro grammar, train box only", med(B, "nrmse_in_ours"), med(B, "nrmse_ext_ours")],
            ["graph-v2, train box only", med(C, "nrmse_in_v2"), med(C, "nrmse_ext_v2")]]
sub = [k for k in tp if tv[k]["recovered_v2"]]
t_acc = f"All {len(tp)} runs (same runs in every row):\n\n" + md(["method", "in-dist NRMSE (median)", "extrapolation NRMSE (median)"], acc_rows(list(tp))) \
    + f"\n\nOnly the {len(sub)} runs where graph-v2 recovered the exact equation (same runs in every row):\n\n" + md(["method", "in-dist NRMSE (median)", "extrapolation NRMSE (median)"], acc_rows(sub))
LE = json.loads(sh("git", "show", "origin/graph-model:results/extract_lean.json"))
flag = [f.split("/")[-1] for f in sh("git", "ls-tree", "-r", "--name-only", "origin/graph-model", "results/graph_models/").split()
        if json.loads(sh("git", "show", f"origin/graph-model:{f}")).get("assume_holds_on_box") is False]
lean = f"{sum(r['ok'] for r in LE)}/{len(LE)} exported graphs Lean-certified; `assume_holds_on_box=false` on {len(flag)}: {', '.join(flag) or 'none'}"
maj = lambda xs: collections.Counter(xs).most_common(1)[0][0]
def cause_v2(r): return "tie" if abs(r["d_lp_rerun"]) < .05 else "search" if r["d_lp_rerun"] > 0 else ("prior" if r["d_lev_rerun"] >= 0 else "likelihood")
CAUSE = {}  # (suite, case) -> majority cause over the diagnosed misses (score-gap notes of graph-ablation / autofe)
for t in {r["target"] for r in J("graph-ablation", "score_gap_v2.jsonl")}: CAUSE["classic", t] = maj([cause_v2(r) for r in J("graph-ablation", "score_gap_v2.jsonl") if r["target"] == t])
for t in {r["truth"] for r in J("autofe", "score_gap_autofe.jsonl")}: CAUSE["autofe", t] = maj([r.get("kind", "out of grammar") for r in J("autofe", "score_gap_autofe.jsonl") if r["truth"] == t])
def cause_gap(d, dlev): return "tie" if abs(d) < .05 else "search" if d > 0 else ("prior" if dlev >= 0 else "likelihood")
OT = J("graph-ablation", "score_gap_other.jsonl")  # wide / Doppler / linreg misses (score_gap_other.py)
GP = J("graph-v2", "v2_gap_pn.jsonl")  # p > n interaction regime: truth vs MAP score
CAUSE["linreg", "p500_n50_int"] = "search" if all(r["truth_minus_map"] > 0 for r in GP) else "mixed"
for k, t in {(r["kind"], r["target"]) for r in OT}: CAUSE[k, t] = maj([cause_gap(r["d_lp"], r["d_lev"]) for r in OT if (r["kind"], r["target"]) == (k, t)])
GN, GD = J("fast-path", "fast_gap_nodeep.jsonl"), J("fast-path", "fast_gap_deep.jsonl")
gap_txt = f"{sum(r['recovered'] for r in GD)}/{len(GD)} recovered with the deep moves against {sum(r['recovered'] for r in GN)}/{len(GN)} without; recovered targets with deep: " + (", ".join(sorted({r['target'] for r in GD if r['recovered']})) or "none") + "."
TR = J("bl-tabpfn", "fm_tabpfn_real.jsonl")  # real data: TabPFN v2 vs graph-v2 (n_train given in the rows)
t_real = md(["kind / split", "rows", "median NRMSE TabPFN", "median NRMSE v2", "v2 better in"],
            [[f"{k} / {sp}", len(g), f"{np.median([r['nrmse_tabpfn'] for r in g]):.3f}", f"{np.median([r['nrmse_v2'] for r in g]):.3f}", f"{np.mean([r['nrmse_v2'] < r['nrmse_tabpfn'] for r in g]):.0%}"]
             for k, sp in sorted({(r["kind"], r["split"]) for r in TR}) for g in [[r for r in TR if (r["kind"], r["split"]) == (k, sp)]]])
RP = J("paper-benchmarks", "real_paper.jsonl"); meth = ["v2", "pysr", "operon", "lasso", "gbm"]
ok = [d for d in sorted({r["dataset"] for r in RP}) if all(any(r["dataset"] == d and r["method"] == m and r.get("r2_in") is not None for r in RP) for m in meth)]
G_ = {(r["dataset"], r["method"]): r for r in RP if r["dataset"] in ok and r["method"] in meth}
rank = {m: [] for m in meth}
for d in ok:
    o = sorted(meth, key=lambda m: -G_[d, m]["r2_in"]); [rank[m].append(o.index(m) + 1) for m in meth]
t_rp = md(["method", "median in-range R2", "median extrapolation R2", "mean rank (in-range)", "median size"],
          [[m, *(f"{np.median([G_[d, m][k] for d in ok]):.3f}" for k in ("r2_in", "r2_ex")), f"{np.mean(rank[m]):.2f}", f"{np.median([G_[d, m]['size'] for d in ok if G_[d, m].get('size') is not None]):.1f}"] for m in meth])
# stress noise sweep: one json per run under results/sweep (stress branch); read in one git cat-file batch
names = sh("git", "ls-tree", "-r", "--name-only", "origin/stress", "results/sweep").split()
blob = subprocess.run(["git", "cat-file", "--batch"], input="".join(f"origin/stress:{n}\n" for n in names), capture_output=True, text=True, check=True).stdout
SW = [json.loads(l) for l in blob.splitlines() if l.startswith("{")]; assert len(SW) == len(names)
RE = [json.loads(sh("git", "show", f"origin/stress:{n}")) for n in sh("git", "ls-tree", "-r", "--name-only", "origin/stress", "results/sweep_7f6ec0d").split()]  # the 9 crashed v2 runs, rerun at 7f6ec0d
key = lambda r: (r["data"], r["snr"], r["fam"], r["seed"], r["method"])
assert len(RE) == 9 and not {key(r) for r in RE} & {key(r) for r in SW}; SW += RE
LIN, INT = ("p100", "p500_n50"), ("p100_int", "p500_n50_int")
assert {r["data"] for r in SW if r["data"].startswith("p")} == set(LIN + INT)
def cnt(data_ok, m, k, v):
    g = [r for r in SW if data_ok(r["data"]) and r["method"] == m and r[k] == v]
    return f"{sum(bool(r['exact']) for r in g)}/{len(g)}" if g else ""
groups = [("linear v2", lambda d: d in LIN, "v2"), ("linear spike-slab", lambda d: d in LIN, "ss"), ("linear SuSiE", lambda d: d in LIN, "susie"), ("linear lasso", lambda d: d in LIN, "lasso"),
          ("linear+interaction v2", lambda d: d in INT, "v2"), ("odd truths v2", lambda d: not d.startswith("p"), "v2")]
def sweep_table(k, vals): return md([k] + [g[0] for g in groups], [[v] + [cnt(ok, m, k, v) for _, ok, m in groups] for v in vals])
t_swf = sweep_table("fam", ["normal", "het1", "het2", "t3", "lognormal", "poisson"]); t_sws = sweep_table("snr", [2, 5, 10, 50])
hard = lambda d_, f_: [r for r in SW if r["data"] == d_ and r["method"] == "v2" and (f_ is None or r["fam"] == f_)]
h1, h2 = hard("p500_n50", "lognormal"), hard("p500_n50_int", None)
sw_hard = f"`p500_n50` LogNormal: v2 {sum(bool(r['exact']) for r in h1)}/{len(h1)} exact; `p500_n50_int` (all families): v2 {sum(bool(r['exact']) for r in h2)}/{len(h2)}."
NSR = J("graph-ablation", "n_scaling_v2.jsonl")
def big_n(t):  # search-limited at large N: at the largest N run, truth outscores the MAP (median d_lp > 0) yet is not recovered
    r = [x for x in NSR if t.startswith(x["eq"])]
    if not r: return ""
    n = max(x["N"] for x in r); r = [x for x in r if x["N"] == n]; d = [x["d_lp"] for x in r if np.isfinite(x["d_lp"])]
    return f"; search at large N (N={n}, median d_lp {np.median(d):+.1f}, {sum(x['recovered'] for x in r)}/{len(r)} recovered)" if d and np.median(d) > 0 and not all(x["recovered"] for x in r) else ""
for l in lose: l.append(CAUSE.get((l[0], [c for s_, c in rowlist if s_ == l[0] and c.startswith(l[1][:50])][0]), "not diagnosed")
          + (big_n(l[1]) if l[0] == "classic" else ""))
t_lose = md(["suite", "case", "v2", "best baseline", "which", "cause (score-gap)"], lose) if lose else "none"
# stress: exact-support recovery under a perturbed generator (stress branch; p100 + p500_n50 pooled)
ST = J("stress", "stress.jsonl") + [dict(r, method="v2 (domain rule)") for f in ("stress_rule.jsonl", "stress_rule_pos.jsonl") for r in J("stress", f)]
sm = sorted({r["method"] for r in ST}); sp = list(dict.fromkeys(r["pert"] for r in ST))
t_str = md(["perturbation"] + sm, [[p] + [(lambda v: f"{sum(v)}/{len(v)}" if v else "")([r["exact"] for r in ST if r["pert"] == p and r["method"] == m]) for m in sm] for p in sp])
# structure-mass calibration (calibration branch): does reported posterior mass track recovery?
CS = J("calibration", "calib_struct.jsonl"); mass = np.array([r["mass"] for r in CS]); rec_ = np.array([r["recovered"] for r in CS], float); edges = [0, .5, .8, .95, 1.01]
t_mass = md(["reported mass", "runs", "mean mass", "fraction recovered"], [[f"{a}-{min(b, 1)}", int(k.sum()), f"{mass[k].mean():.2f}", f"{rec_[k].mean():.2f}"] for a, b in zip(edges, edges[1:]) for k in [(mass >= a) & (mass < b)] if k.any()]) + f"\n\nBrier {np.mean((mass - rec_) ** 2):.3f} over {len(CS)} runs."
# Lean v2, autofe 800-run grid, n-scaling
LV = json.loads(sh("git", "show", "origin/graph-model:results/extract_lean_v2.json"))
A8 = J("autofe", "v2_autofe800.jsonl"); AO = [r for t in "linear lin_ln lin_exp lin_x1x2 lin_x3_x4 gravity control single-exp single-exp-sat poisson-size".split() for r in J("autofe", f"autofe_{t}.jsonl")]
t_a8 = md(["truth", "graph-v2", "autofe library"], [[t, f"{np.mean([r['v2']['exact'] for r in A8 if r['truth'] == t]):.2f}", f"{np.mean([r['ours']['exact'] for r in AO if r['truth'] == t]):.2f}"] for t in sorted({r["truth"] for r in A8})]
          + [["all (%d runs)" % len(A8), f"{np.mean([r['v2']['exact'] for r in A8]):.2f}", f"{np.mean([r['ours']['exact'] for r in AO if r['truth'] in {x['truth'] for x in A8}]):.2f}"]])
NS = J("graph-ablation", "n_scaling_v2.jsonl"); Ns = sorted({r["N"] for r in NS})
t_ns = md(["equation"] + [f"N={n}" for n in Ns], [[e] + [(lambda v: f"{sum(v)}/{len(v)}" if v else "")([r["recovered"] for r in NS if r["eq"] == e and r["N"] == n]) for n in Ns] for e in sorted({r["eq"] for r in NS})])
fp = collections.defaultdict(list)
for r in rows("fm_linreg.jsonl", "baselines"): fp[r["method"]].append(r["fp"])
for r in rows("linreg_ours.jsonl", "graph-linear"): fp["graph (linreg sampler)"].append(r["fp"])
t_fp = md(["method", "runs", "mean false positives", "frac runs with 0 FP"], [[m, len(v), f"{np.mean(v):.2f}", f"{np.mean(np.array(v) == 0):.2f}"] for m, v in sorted(fp.items())])
v2 = sorted({s for s in SUITES if tot(s, "v2")})
TIP = sh("git", "log", "origin/graph-v2", "-1", "--format=%h").strip(); CODE = "fbadc8b"; sh("git", "merge-base", "--is-ancestor", CODE, "origin/graph-v2")  # fails loudly if the code commit is not on graph-v2
SRC = {u: sh("git", "log", "origin/graph-v2", "-1", "--format=%h", "--", f"results/v2_{u}.jsonl").strip() for u in "sanity classic wide autofe linreg single ode odd".split()}
HEAD = SRC["classic"]  # commit of the result files; the branch tip can be ahead (bug fixes without reruns)
V2S = rows("v2_sanity.jsonl"); FG = J("fast-path", "final_gap.jsonl")
head_rows = [[u, "%d/%d" % tot(u, "v2") if u != "sanity" else f"{sum(bool(r['recovered']) for r in V2S)}/{len(V2S)}", f"graph-v2 results/v2_{u}.jsonl @ {SRC[u]}", "current" if SRC[u] == HEAD else "stale"] for u in SRC] \
          + [["poisson", "%d/%d" % tot("poisson", "v2"), f"graph-v2 results/v2_poisson.jsonl @ {sh('git', 'log', 'origin/graph-v2', '-1', '--format=%h', '--', 'results/v2_poisson.jsonl').strip()}", "current"], ["srbench, `v2` rows", "%d/%d" % tot("srbench", "v2"), "srbench results/srb_run.jsonl; code 473bdb0 (fast-path), older than fbadc8b", "older code"], ["srbench, `v2b` rows", "%d/%d" % tot("srbench", "v2b"), "srbench results/srb_run.jsonl; code graph-v2 fbadc8b (rows carry a `code` field; budget as recorded in the rows)", "current code"], ["9 search misses (gap)", f"{sum(r['recovered'] for r in FG)}/{len(FG)}", "fast-path results/final_gap.jsonl", "(fast-path)"]]
t_head = md(["suite", "graph-v2 recovered", "source", "status"], head_rows)
txt = f"""# One EML graph model vs the specialised pipelines (auto-generated by `make_report.py`)

## Read first: the fixed-suite rates do not carry over to random truths
Branch `rand-bench` (`c02a27e`, `notes/rand_bench.md`; code fbadc8b; numbers copied from that note). Fresh truths per seed, strict recovery, 300 s / 4.5 GB per draw (over budget counts as failure; 92/420 draws).

| draws | graph-v2 strict | graph-v2 numeric | lasso strict | fixed-suite rate |
|---|---|---|---|---|
| jittered classic laws (`rand_classic`) | 41/120 (34%) | 52/120 | 0/120 | classic 212/240 (88%) |
| same, v2's noise family, SNR >= 10, N >= 200 (closest like-for-like) | 20/32 (62%) | | | classic 88% |
| fully random draws (`sim_rand`) | 86/300 (29%) | 127/300 | 14/300 | odd 15/16 |

(That was part 1; part 2 below now explains most of the gap and adds PySR. Operon and BMS have still not been run on these draws.)

{open('notes/dev_status.md').read()}
Stress is final at `f8052cc`; its tables are in the noise sweep and mismatched-generator sections below.

## Graded by the auditor (column `right`, leading count)
{open("results/right.md").read()}
The tables below use each runner's own verdict (`exact_runner`), which is not comparable between packages.

**Headline: graph-v2 `{HEAD}`** (code `{CODE}`: scoring fixes A + B, fast path and deep moves; RSS about 0.5 GB). Every suite below is read from `results/v2_*.jsonl` on that commit, so all rows come from one code version. The graph-v2 branch tip is `{TIP}`.

{t_head}

Earlier measurement of the deep moves (fast-path `bc7cca9`, `notes/deep_lines.md`): classic 211/240 with them against 207/240 without, at +55% wall time; 7 runs gained and 4 lost, so part of the difference is search noise. 

**Setup.** Same suites, several methods; a cell is "recovered runs / runs". Branches read: {', '.join(BRANCHES)}. Baseline columns are our ports (fm_*.py, classic_*.py) unless marked [ref pkg] (the reference packages from bl-ref); `gram:*` columns are grammar-ablation variants of our own model, excluded from 'where we lose'. bl-grid (branch `bl-grid`, `blgrid_*.jsonl`) supplies the baseline cells for wide / single / ode / autofe / odd / poisson and supersedes older rows of the same method on those suites; OOM = the macro grammar ran out of memory (autofe, odd). On poisson the baseline cells use bl-grid's `exact` flag (sklearn and GLM are not symbolic, so 0/48 mostly says they return no exact structure, not that they predict badly; see `notes/poisson.md` for deviances). Blank = not run; settings (seeds, noise) differ per suite, so compare within a row.
graph-v2 status: {"results for " + ", ".join(v2) if v2 else "none yet"}. Its linreg cells come from `v2_linreg.jsonl` when present (otherwise the graph-linear sampler). srbench / grammar-ablation results are not yet included (no `srb_*` / `gram_*` jsonl pushed). Hand-check figure: `figures/unified_recovery_ugly.png`.

![recovery](../figures/unified_recovery.png)

## 1. Does it recover the symbolic equation?
{t_rec}

Per suite:
{chr(10).join(sym)}

## 2. Is it accurate?
TabPFN is a prediction-only baseline (no equation); NRMSE after training on the lower 70% of each input box, tested on the upper 30% (bl-tabpfn). The 'old graph' is not in this comparison: the `ours` columns in bl-tabpfn are the macro grammar, so rows are labelled as such.\n\n{t_acc}\n\nLean: {lean}. graph-v2 MAPs: {sum(r['ok'] for r in LV)}/{len(LV)} expressible exports certified.

## 3. Are the error bars calibrated?
Laplace coverage at nominal 90%: constants {cal_c:.3f}, predictions {cal_p:.3f}; fraction of constant cells below 0.85: {bad:.2f}. These are simulations of single-formula cases, not every suite.

{t_cal}

## 4. Is it fast?
Classic suite median s/run: old graph {nq:.0f}; {', '.join(f'{m} {v:.0f}' for m, v in nk.items())}. The graph model is slower than SINDy and SISSO wherever those succeed; Operon/BMS times are their 120 s budget caps.

{t_sec}

## 5. Is it parsimonious?
Linear regression (p = 100-1000) false positives; a method is parsimonious when it has no spurious terms.

{t_fp}

## Robustness to a mismatched generator (stress branch)\nExact-support recovery (5 seeds x regimes p100, p500_n50 pooled); `v2 (domain rule)` rows come from the domain-rule rerun.\n\n{t_str}\n\n## Calibration of the structure posterior (calibration branch)\nDoes the reported posterior mass of the MAP structure track how often it is exactly right? **Pre-fix numbers** (g = N evidence, equivalent graphs counted separately). After the fix in calibration `de10e70` (Zellner-Siow, snapped/free forms of one structure merged; `notes/structure_mass.md`): Brier 0.080, ECE 0.096 (pre-fix state mass: Brier 0.131, ECE 0.159), copied from that note, not recomputed here.\n\n{t_mass}\n\n## Larger grids\nautofe 800-run grid (p 5/10, N 200/1000, SNR 2/10):\n\n{t_a8}\n\nRecovery vs N for the prior-miss equations (graph-ablation `n_scaling_v2`, 1%/5% noise, 3 seeds each pooled):\n\n{t_ns}\n\n## Real data: TabPFN v2 vs graph-v2 (bl-tabpfn `fm_tabpfn_real.jsonl`)
SRBench Feynman / Strogatz and two tabular sets; NRMSE on held-out data (ext = upper box not seen in training).

{t_real}

## Other results (headline numbers copied from branch notes, not recomputed)
- **graph-v2 fixes A + B** (commit e5f0fe6): lp is now a function of the structure alone (fixed multi-start), and the code is Kraft-valid (constant flag, top 4/5 : 1/5, pointer mass). Sanity 80/80, classic 206/240 unchanged; only classic and sanity were rerun after the fix, other suites not.
- **SVI** (graph-svi `notes/svi_graph.md`): never wins. Sanity+classic correctness 17/24 SVI alone, 23/24 SVI-init + MCMC, 24/24 plain MCMC. Linreg time to recovery is 110-3000x slower than the sampler, and it still misses 15-60% of true inputs at p = 500-1000; SVI alone finds the interaction in 0/20 seeds.
- **Sampler check** (sampler-check `notes/sampler_check.md`): on tiny graphs no move shows a detailed-balance error (45 tests, max |z| 2.6, as expected under the null); the chain needs about 2x more draws than i.i.d. sampling. The caveat that mattered was in graph-v2's own target (lp depended on the first visit's constants), which is what fix A addresses.
- **Theory** (sampler-check `notes/theory.md`): at fa6b1a6 the 2^-bits code failed Kraft as coded (fixed by fix B) and the honest name is two-part MDL / Bayesian model selection over EML programs; "Solomonoff" without a qualifier does not fit since the class is not universal.
- **Fast path** (fast-path `notes/fast_path.md`): same posterior and exact scores, only the search order changes (shallow chains, early stop, expansion check). Linreg recovery equals full v2 in 11/12 regimes (`p500_n50_int` 3/5 vs v2 0/5) at 1.7-15 s per run against 9-93 s; classic is unchanged run by run (205/240) at 23% less time. Not recovered by it: tied-coefficient linear models outside its grammar (10-23% of the posterior at N = 50).
- **Memory fix** (fast-path commit 23494f3): the library no longer keeps columns; peak memory 7.0 -> 0.36 GB at N = 1000 and 0.81 GB at N = 10000, same MAPs on sanity. This is what lets the large-N runs (relativistic at N >= 3000 in `n_scaling_v2` ran out of memory before it) fit.
- **Deep moves on the 9 search misses** (fast-path commit 7bdf1d0, `fast_gap_{{nodeep,deep}}.jsonl`): {gap_txt}
- **Deep search** (deep-search `notes/deep_search.md`): Bateman, Haldane, relativistic and Planck are score problems at N = 300 that flip to the truth by N = 1000-3000; competitive inhibition is a search problem. The coordinator also reported deep moves recovering 4 of 9 search misses and a fast-path memory fix; I could not find either in the pushed notes (the fast-path task is listed there as queued), so they are not reported here.

## Real tabular data (paper-benchmarks `real_paper.jsonl`, OpenML-CTR23)
{len(ok)} datasets where all five methods returned a result; one train / extrapolation split per dataset, no TabPFN. graph-v2 timed out (900 s) on airfoil_self_noise and concrete_compressive_strength, so those two are excluded (a loss for v2, not a tie).

{t_rp}

## Noise sweep: family and SNR (stress `notes/noise_sweep.md`, `results/sweep/`, 2 seeds, {len(SW)} of 2400 runs)
graph-v2 fbadc8b with the domain rule, plus the 9 runs that crashed there (empty greedy path), rerun at **7f6ec0d** (`results/sweep_7f6ec0d/`): all finish in 1-13 s, {sum(bool(r['exact']) for r in RE)}/{len(RE)} recovered ({min(r['tp'] for r in RE)}-{max(r['tp'] for r in RE)} of 5 true inputs, {sum(r['fp'] for r in RE)} false positives), counted here as run and failed. Cells are exact recoveries / runs present; each "linear" column pools N = 2000 (p = 100) with N = 50 (p = 500). 29 graph-v2 runs are still missing (OOM / timeout, all `p100` / `p100_int` LogNormal or Poisson) and count as not run. They are the hard cells, so v2's LogNormal and Poisson ratios are optimistic relative to the baselines'. Baselines cannot represent an interaction and have no exactness on odd truths, so those columns are v2 only. Poisson "SNR" is a count level, not comparable to the others.

By noise family (SNRs pooled):

{t_swf}

By SNR (families pooled):

{t_sws}

Where v2 fails outright: {sw_hard} Spike-and-slab on log y gets 6/8 on the LogNormal cell (note). The LogNormal one is a search failure per the note: the true graph scores about 36 nats above the MAP found.

## Where we lose
Every (suite, case) where a baseline's recovery rate beats graph-v2's. Cause = majority class of the diagnosed misses in the score-gap notes: *search* (truth scores higher than the MAP, sampler missed it), *prior* / *likelihood* (the target prefers the MAP), *tie*, *out of grammar* (truth not scorable). Diagnosed: nine classic equations, autofe cells, Doppler, three wide equations, linreg p250 / p250_int.

{t_lose}

Paper benchmarks (paper-benchmarks): Nguyen 1-12 uses the numeric criterion (Operon column = MSE-selected model, 7/36; its default MDL selection gets 0/36) (max error < 1% of the range on a noiseless grid) for every method; graph-v2's strict structure criterion on the same runs is lower (10/36 in the note). **Nguyen is a loss (19/36 vs PySR 31/36) and is kept as one by decision.** Owner decision: integer powers and high-degree polynomials stay expensive in the prior, because dense high-degree polynomials are rare in real laws. paper-benchmarks `16f1118` diagnoses the 17 numeric failures as 9 prior misses, 6 likelihood misses and 2 search misses (nguyen10): the true polynomial costs 20.1 / 29.4 / 42.2 / 53.5 bits at degree 3 / 4 / 5 / 6 (about 12 bits per extra power), against 11-19 bits for the cheaper exp / sin forms v2 returns instead. Single powers are cheap, through the sq / cube / sqrt / inv nodes (not through exp(c ln x), which costs more). Prior code length in bits, measured by the coordinator session with `G.bits` at fbadc8b, p = 2 (reported to me, not rerun here):\n\n| term | bits |\n|---|---|\n| x | 4.1 |\n| x^2 | 8.7 |\n| x^3 | 10.2 |\n| x^4 | 13.3 |\n| sqrt x | 9.2 |\n| 1/r^2 | 13.8 |\n| x^1.5 | 17.5 |\n| x^c, free c | 16.9 |\n| exp(4 ln x) | 24.2 |\n| x^4 + x^3 + x^2 + x (4 roots) | 32.4 plus 3 extra coefficient charges |\n\nOnly sums of many powers pay the roughly 12 bits per extra power. SINDy rows are graph-v2 only. N3finemap: exact support, 3 causal SNPs per trait; no method gets it on either trait.\n\nSee also (not pooled): `notes/poisson.md` (poisson branch), `notes/ablation_v2.md` and `notes/score_gap_v2.md` (graph-ablation), `notes/paper_benchmarks.md` (dataset table only, no method run).
"""
open("notes/SUMMARY.md", "w").write(txt)
print(txt)
