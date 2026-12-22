"""Tables of core_poly.py. usage: python core_report.py [NAME=FILE ...] (default: every results/core_*.jsonl) ; `python core_report.py classes FILE` = failure classes of a graph-model file.
visible = every true term has |t| >= 4 in the OLS fit of the true form (the truth can be seen in the data at all).  A v2 fit over 120 reference s counts as failed in the 120 s columns (exact = no, error = 1); PySR, BMS stop at 120 s."""
import sys, json, glob, os, collections, itertools, numpy as np
load = lambda f: {r["seed"]: r for r in map(json.loads, open(f))}
GROUPS = dict(product=("prod2", "prod3"), ratio=("ratio", "ratio3", "ratio3sq"), power=("square", "cube"), poly=("poly2", "poly3", "poly4"), quad=("quad2", "quad3", "quad4", "quad5"), sparsequad=("sparsequad",), interaction=("inter1", "inter2", "inter3"))
G = {f: g for g, fs in GROUPS.items() for f in fs}; GRAPH = lambda r: "lp_rule" in r or r["method"] == "v2"
late = lambda r: GRAPH(r) and r["secs"] > 138  # 120 s + 15%: the deadline is checked once per sweep
ex = lambda r: bool(r["exact"]) and not late(r); err = lambda r, k: 1. if late(r) else min(1., r[k])
def table(F):
    S = sorted(set.intersection(*[set(d) for d in F.values()])); print(f"{len(S)} datasets run by every method listed; cells: exact / n, on visible truths\n")
    print("| method | exact 120 s | visible | " + " | ".join(GROUPS) + " | in: median, capped mean | ex: median, capped mean | failed | median s |\n|" + "---|" * (len(GROUPS) + 7))
    for m, d in F.items():
        R = [d[s] for s in S]; V = [r for r in R if r["tmin"] >= 4]; c = lambda Q: f"{sum(map(ex, Q))}/{len(Q)}"; i, e = [np.array([err(r, k) for r in R]) for k in ("mae_in", "mae_ex")]
        print(f"| {m} | {c(R)} | {c(V)} | " + " | ".join(c([r for r in V if G[r['form']] == g]) for g in GROUPS) + f" | {np.median(i):.3f}, {i.mean():.3f} | {np.median(e):.3f}, {e.mean():.3f} | {sum(r['status'] not in ('ok', 'check_timeout') or late(r) for r in R)} | {np.median([r['secs'] for r in R]):.0f} |")
    return S
def pair(a, b): from scipy.stats import binomtest; return f"{a} / {b} (p = {binomtest(int(a), int(a + b)).pvalue if a + b else 1:.2g})"
def arms(F, B=20000):  # paired arms on the same seeds: squared error first, then MAE, right equations, extra terms, length; differences with 90% bootstrap intervals over data sets
    S = sorted(set.intersection(*[set(d) for d in F.values()])); W = np.random.default_rng(0).integers(len(S), size=(B, len(S))); cap = lambda d, k: np.array([1. if late(d[s]) else min(1., d[s][k]) for s in S]); extra = lambda r: max(0, len(r.get("roots", [])) - r["K"])
    print(f"{len(S)} data sets\n\n| arm | MSE in: median, capped mean | MSE ex: median, capped mean | MAE in | MAE ex | exact | exact, visible | extra terms: runs, total | median nodes | no answer | s: median, max |\n|" + "---|" * 11)
    for m, d in F.items():
        R = [d[s] for s in S]; V = [r for r in R if r["tmin"] >= 4]; e = [extra(r) for r in R]; c = [cap(d, k) for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")]
        print(f"| {m} | " + " | ".join(f"{np.median(v):.2g}, {v.mean():.4f}" for v in c) + f" | {sum(map(ex, R))}/{len(R)} | {sum(map(ex, V))}/{len(V)} | {sum(x > 0 for x in e)}, {sum(e)} | {np.median([r.get('size', 0) for r in R]):.0f} | {sum(r['status'] not in ('ok', 'check_timeout') or late(r) for r in R)} | {np.median([r['secs'] for r in R]):.0f}, {max(r['secs'] for r in R):.0f} |")
    N = list(F); print("\n| b against a | capped mean MSE in, b / a | capped mean MSE ex, b / a | exact b - a | exact only b / only a (McNemar p) | MSE in lower / higher by > 5% (sign test p) |\n|" + "---|" * 6)
    def ratio(a, b, k): x, y = cap(F[a], k), cap(F[b], k); t = y[W].mean(1) / x[W].mean(1); return f"{y.mean() / x.mean():.2f} [{np.quantile(t, .05):.2f}, {np.quantile(t, .95):.2f}]"
    for a, b in itertools.combinations(N, 2):
        x, y = cap(F[a], "mse_in"), cap(F[b], "mse_in"); e = np.array([ex(F[b][s]) - ex(F[a][s]) for s in S]); t = e[W].sum(1)
        print(f"| {b} against {a} | {ratio(a, b, 'mse_in')} | {ratio(a, b, 'mse_ex')} | {e.sum():+d} [{np.quantile(t, .05):.0f}, {np.quantile(t, .95):.0f}] | {pair((e > 0).sum(), (e < 0).sum())} | {pair((y < .95 * x).sum(), (y > 1.05 * x).sum())} |")
    print("\n| form | n | " + " | ".join(f"{m}: exact, MSE in, MAE in (capped means)" for m in N) + " |\n|" + "---|" * (len(N) + 2))
    for g, fs in GROUPS.items():
        I = [i for i, s in enumerate(S) if F[N[0]][s]["form"] in fs]; print(f"| {g} | {len(I)} | " + " | ".join(f"{sum(ex(F[m][S[i]]) for i in I)}, {cap(F[m], 'mse_in')[I].mean():.4f}, {cap(F[m], 'mae_in')[I].mean():.3f}" for m in N) + " |")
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
    elif sys.argv[1:2] == ["arms"]: arms({a.split("=")[0]: load(a.split("=")[1]) for a in sys.argv[2:]})
    else: table({a.split("=")[0]: load(a.split("=")[1]) for a in sys.argv[1:]} or {os.path.basename(f)[5:-6]: load(f) for f in sorted(glob.glob("results/core_*.jsonl"))})
