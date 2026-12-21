"""Tables from results/sweep/*.json -> markdown (stdout). One table per data group (linreg p100 / p100_int / p500_n50 / p500_n50_int; odd truths pooled), rows = family x snr, columns = methods."""
import json, glob, collections, numpy as np, sys
R = [json.load(open(f)) for f in glob.glob("results/sweep/*.json")]; D = collections.defaultdict(list)
grp = lambda d: d if d.startswith("p") else "odd (8 truths)"
for r in R: D[grp(r["data"]), r["fam"], r["snr"], r["method"]].append(r)
M = ("v2", "ss", "susie", "lasso", "pois"); f = lambda v: np.mean(v) if len(v) else float("nan")
def cell(v, poisson):
    if not v: return "-"
    ex = [r["exact"] for r in v if r["exact"] is not None]; fp = [r["fp"] for r in v if "fp" in r]; cov = [c for r in v for c in r.get("cov", [])]
    s = f"{sum(ex)}/{len(ex)}" if ex else f"n={len(v)}"; s += f" fp{f(fp):.1f}" if fp else f" K{f([r['nsel'] for r in v]):.1f}"; s += f" R2 {np.median([r['r2'] for r in v]):.3f}"
    if poisson: s += f" dev {np.median([r['dev'] for r in v]):.1f}"
    if cov: s += f" cov{f(cov):.2f}"
    return s + f" {f([r['secs'] for r in v]):.0f}s" + (f" [{','.join(collections.Counter(r['chosen'] for r in v).keys())}]" if v[0]["chosen"] else "")
for g in dict.fromkeys(grp(r["data"]) for r in R):
    print(f"\n### {g}\n\ncell = exact/n (n/a: n = runs)  fp (or K = mean #selected terms)  median test R2  [median Poisson deviance]  cov90  mean secs  [families chosen by v2]\n\n| family | snr | " + " | ".join(M) + " |\n|---|---|" + "---|" * len(M))
    for fam in ("normal", "het1", "het2", "t3", "lognormal", "poisson"):
        for s in (2, 5, 10, 50):
            if any(D.get((g, fam, s, m)) for m in M): print(f"| {fam} | {s} | " + " | ".join(cell(D.get((g, fam, s, m), []), fam == "poisson") for m in M) + " |")

print("\n### odd truths, v2 exact by truth (all families and SNRs pooled; runs in brackets)\n\n| truth | exact | runs |\n|---|---|---|")
for t in sorted({r["data"] for r in R if not r["data"].startswith("p")}):
    v = [r for r in R if r["data"] == t and r["method"] == "v2"]; print(f"| {t} | {sum(r['exact'] for r in v)} | {len(v)} |")
