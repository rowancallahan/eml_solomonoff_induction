"""Tables of core_poly.py. usage: python core_report.py [NAME=FILE ...] (default: every results/core_*.jsonl) ; `python core_report.py classes FILE` = failure classes of a graph-model file.
visible = every true term has |t| >= 4 in the OLS fit of the true form (the truth can be seen in the data at all).  A v2 fit over 120 reference s counts as failed in the 120 s columns (exact = no, error = 1); PySR, BMS stop at 120 s."""
import sys, json, glob, os, collections, numpy as np
load = lambda f: {r["seed"]: r for r in map(json.loads, open(f))}
GROUPS = dict(product=("prod2", "prod3"), ratio=("ratio", "ratio3", "ratio3sq"), power=("square", "cube"), poly=("poly2", "poly3", "poly4"), quad=("quad2", "quad3", "quad4", "quad5"), sparsequad=("sparsequad",), interaction=("inter1", "inter2", "inter3"))
G = {f: g for g, fs in GROUPS.items() for f in fs}; GRAPH = lambda r: "lp_rule" in r or r["method"] == "v2"
late = lambda r: GRAPH(r) and r["secs"] > 120
ex = lambda r: bool(r["exact"]) and not late(r); err = lambda r, k: 1. if late(r) else min(1., r[k])
def table(F):
    S = sorted(set.intersection(*[set(d) for d in F.values()])); print(f"{len(S)} datasets run by every method listed; cells: exact / n, on visible truths\n")
    print("| method | exact 120 s | visible | " + " | ".join(GROUPS) + " | in: median, capped mean | ex: median, capped mean | failed | median s |\n|" + "---|" * (len(GROUPS) + 7))
    for m, d in F.items():
        R = [d[s] for s in S]; V = [r for r in R if r["tmin"] >= 4]; c = lambda Q: f"{sum(map(ex, Q))}/{len(Q)}"; i, e = [np.array([err(r, k) for r in R]) for k in ("mae_in", "mae_ex")]
        print(f"| {m} | {c(R)} | {c(V)} | " + " | ".join(c([r for r in V if G[r['form']] == g]) for g in GROUPS) + f" | {np.median(i):.3f}, {i.mean():.3f} | {np.median(e):.3f}, {e.mean():.3f} | {sum(r['status'] not in ('ok', 'check_timeout') or late(r) for r in R)} | {np.median([r['secs'] for r in R]):.0f} |")
    return S
def cls(r):  # failure class of a graph-model run; truth and pick scored by the same model under the reported noise family
    if ex(r): return "exact"
    if r["status"] != "ok" or late(r): return "unfinished"
    d = r["lp_true_rule"] - r["lp_rule"]; ev = (r["lp_true_rule"] - r["lpr_true_rule"]) - (r["lp_rule"] - r["lpr_rule"])
    return "search" if d > .5 else "prior" if ev > .5 else "likelihood"
def classes(f):
    R = list(load(f).values()); C = ("exact", "search", "prior", "likelihood", "unfinished"); print("| form | " + " | ".join(C) + " | of the misses, visible |\n|" + "---|" * 7)
    for g in [*GROUPS, None]:
        Q = [r for r in R if g in (None, G[r["form"]])]; c = collections.Counter(map(cls, Q)); print(f"| {g or 'all'} | " + " | ".join(str(c[k]) for k in C) + f" | {sum(not ex(r) and r['tmin'] >= 4 for r in Q)} |")
if __name__ == "__main__":
    if sys.argv[1:2] == ["classes"]: classes(sys.argv[2])
    else: table({a.split("=")[0]: load(a.split("=")[1]) for a in sys.argv[1:]} or {os.path.basename(f)[5:-6]: load(f) for f in sorted(glob.glob("results/core_*.jsonl"))})
