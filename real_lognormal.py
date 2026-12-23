"""Does the lognormal answer lose squared error because it predicts the conditional MEDIAN mu? Under LogN(ln mu, sigma) the mean is mu exp(sigma^2 / 2). Stored fits only: sigma^2 = sum(ln y - ln mu)^2 / (N - 1 - number of terms) on the training rows of the fold (inner constants not counted).
usage: python real_lognormal.py -> per part of the sets: error of the stored answer, of the mean, and Operon / PySR / TabPFN beside it; squared and absolute error -> results/real_lognormal.json"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, glob, collections, numpy as np; from multiprocessing import get_context; sys.path.append("audit")
from real_table import SIM
K = dict(ours="ours", operon="operon_mdl", pysr="pysr_pick", tabpfn="tabpfn", gbm="gbm", ridge="ridge")
def job(a):
    n, new, R = a; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if new == 2 else {}; D = __import__("real_new" if new else "real_cv"); A, B, ln, s2s = collections.Counter(), collections.Counter(), 0, []
    for f in range(5):
        X, y, Z, z = D.split(n, f"f{f}"); P = {m: np.array(R[f"f{f}", m]["out"][o]["pred"], float) for m, o in K.items()}; o = R[f"f{f}", "ours"]["out"]["ours"]; P["mean"] = P["ours"]
        if o["noise"] == "lognormal":
            r = np.log(y) - np.log(np.array(o["fit"], float)); assert np.isfinite(r).all(), (n, f); s2 = float(r @ r / max(1, len(y) - 1 - o["K"])); P["mean"] = P["ours"] * np.exp(s2 / 2); ln += 1; s2s.append(s2)
        b2, b1 = ((z - y.mean()) ** 2).sum(), np.abs(z - np.median(y)).sum(); B["2"] += b2; B["1"] += b1
        for m, p in P.items(): ok = np.isfinite(p).all(); A[m, "2"] += ((p - z) ** 2).sum() if ok else b2; A[m, "1"] += np.abs(p - z).sum() if ok else b1
    return dict(set=n, new=new, lognormal=ln, s2=float(np.median(s2s)) if s2s else None, **{f"{m}_{q}": float(v / B[q]) for (m, q), v in A.items()})
if __name__ == "__main__":
    import posterior as P; J = []
    for d, new in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):
        G = collections.defaultdict(dict); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"results/{d}/*.jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        [G[r["dataset"]].setdefault((r["split"], r["method"]), r) for f in fs for r in map(json.loads, open(f)) if r["split"][0] == "f" and r["method"] in K]; J += [(n, new, v) for n, v in G.items() if n not in SIM]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as Q: E = Q.map(job, J, chunksize=1)
    json.dump(E, open("results/real_lognormal.json", "w")); c = lambda v: min(1., v)
    for q, t in (("2", "squared error / training mean"), ("1", "absolute error / training median")):
        print(f"\n### {t}\n\n| sets | n | " + " | ".join(["ours", "mean", *list(K)[1:]]) + " | gain of the mean over ours, 80% / 95% | mean against Operon |\n|" + "---|" * (len(K) + 5))
        for name, S in (("older, normal in all folds", [e for e in E if e["new"] < 2 and not e["lognormal"]]), ("older, lognormal in some fold", [e for e in E if e["new"] < 2 and e["lognormal"]]), ("added, normal", [e for e in E if e["new"] == 2 and not e["lognormal"]]), ("added, lognormal", [e for e in E if e["new"] == 2 and e["lognormal"]]), ("all measured", E)):
            v = lambda m: np.array([c(e[f"{m}_{q}"]) for e in S]); g = lambda a, b: (lambda z: f"{np.median(z):+.3f} ({np.percentile(z, 10):+.3f}..{np.percentile(z, 90):+.3f} / {np.percentile(z, 2.5):+.3f}..{np.percentile(z, 97.5):+.3f})")(P.error(v(a) - v(b))); print(f"| {name} | {len(S)} | " + " | ".join(f"{v(m).mean():.3f}" for m in ["ours", "mean", *list(K)[1:]]) + f" | {g('ours', 'mean') if any(e['lognormal'] for e in S) else ''} | {g('operon', 'mean')} |")
