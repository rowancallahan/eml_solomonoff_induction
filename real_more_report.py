"""Report on the measured sets, stored fits only: squared and absolute error, gain of the equation and of more evidence over every method (80% and 95%), cells, worst sets against ridge row by row, lengths on one common count. usage: python real_more_report.py [grade] -> results/real_measured.json, tables
Length: tokens of the written equation (inputs, constants, operators, functions; a square counts one); ours with a coefficient per term and the intercept.
linear / mixed / nonlinear: share of what the better of TabPFN and boosting explains that ridge explains too: >= .95, .5 to .95, < .5; no signal: the better one has error > .95. Described from the rivals' held-out errors, so a set where they were lucky leans to nonlinear."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, re, json, glob, collections, numpy as np; from multiprocessing import get_context; sys.path.append("audit")
from real_table import SIM
K = dict(ours="ours", operon="operon_mdl", pysr="pysr_pick", tabpfn="tabpfn", gbm="gbm", ridge="ridge", lasso="lasso", linear="linear", susier="susier_all", boom="boom_all"); O = ["tabpfn", "gbm", "operon", "pysr", "ridge", "lasso", "linear", "boom", "susier"]
NUM = r"(?:(?<=\()-)?\d+\.?\d*(?:[eE][-+]?\d+)?"
def length(t): t = re.sub(r"\^ ?\(?2\.?0*\)?(?![\d.])", " square ", t); return len(re.findall(NUM + r"|[A-Za-z_]\w*|[-+*/^]", t))
def own(o): t = o["key"].replace("exp: ", "exp "); return len(re.findall(r"[A-Za-z]\w*|\b1\b|[+*]", re.sub(r" \+ ", " + ", t))) + 2 * o["K"] + 1 + (o["K"] > 0)
def job(a):
    n, new, R = a; os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if new == 2 else {}; D = __import__("real_new" if new else "real_cv"); from dense_check import dense; A, B, L, W = collections.Counter(), collections.Counter(), collections.defaultdict(list), []
    for f in range(5):
        X, y, Z, z = D.split(n, f"f{f}"); P = {m: np.array(R[f"f{f}", m]["out"][o]["pred"], float) for m, o in K.items()}; o = R[f"f{f}", "ours"]["out"]["ours"]; lev, q = dense(X, y, Z); P["more"] = q if lev > o["lp"] else P["ours"]; b2, b1 = (z - y.mean()) ** 2, np.abs(z - np.median(y)); B[2] += b2.sum(); B[1] += b1.sum()
        for m, p in P.items(): ok = np.isfinite(p).all(); A[m, 2] += ((p - z) ** 2).sum() if ok else b2.sum(); A[m, 1] += np.abs(p - z).sum() if ok else b1.sum()
        L["ours"].append(own(o)); [L[m].append(length(R[f"f{f}", m]["out"][K[m]]["eq"])) for m in ("operon", "pysr")]; p = np.where(np.isfinite(P["ours"]), P["ours"], y.mean()); W.append(((p - z) ** 2 - (P["ridge"] - z) ** 2).tolist())
    d = [(np.sum(w) / B[2], np.max(w) / B[2]) for w in W]; return dict(set=n, new=new, len={k: float(np.median(v)) for k, v in L.items()}, folds=[float(q) for q, _ in d], top=[float(q) for _, q in d], **{f"{m}{q}": float(v / B[q]) for (m, q), v in A.items()})
def grade():
    J = []
    for d, new in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):
        G = collections.defaultdict(dict); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"results/{d}/*.jsonl"), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        [G[r["dataset"]].setdefault((r["split"], r["method"]), r) for f in fs for r in map(json.loads, open(f)) if r["split"][0] == "f" and r["method"] in K]; J += [(n, new, v) for n, v in G.items() if n not in SIM]
    with get_context("spawn").Pool(3, maxtasksperchild=1) as Q: json.dump(Q.map(job, J, chunksize=1), open("results/real_measured.json", "w"))
if __name__ == "__main__":
    if sys.argv[1:] == ["grade"]: grade()
    import posterior as P; E = json.load(open("results/real_measured.json")); T = {r["set"]: r for f in ("", "_more") for r in json.load(open(f"results/real_tags{f}.json"))}; c = lambda e, k: min(1., e[k]); assert len(E) == 103
    def kind(e): b = 1 - min(c(e, "tabpfn2"), c(e, "gbm2")); s = (1 - c(e, "ridge2")) / max(b, 1e-9); return "no signal" if b < .05 else "linear" if s >= .95 else "mixed" if s >= .5 else "nonlinear"
    A = [e for e in E if e["new"] == 2]; F = [e for e in E if e["new"] < 2]
    for t, Z in (("64 new sets", A), ("39 older sets", F), ("all 103", E)):
        for q, name in ((2, "squared error"), (1, "absolute error")):
            print(f"\n### {t}, {name}: equation {np.mean([c(e, f'ours{q}') for e in Z]):.3f}, more evidence {np.mean([c(e, f'more{q}') for e in Z]):.3f}\n\n| over | its error | equation, gain | 80% | 95% | more evidence, gain | 80% | 95% |\n|---|---|---|---|---|---|---|---|")
            for m in O: r = [f"| {m} | {np.mean([c(e, f'{m}{q}') for e in Z]):.3f}"] + [(lambda z: "{:+.3f} | {:+.3f} to {:+.3f} | {:+.3f} to {:+.3f}".format(*np.percentile(z, [50, 10, 90, 2.5, 97.5])))(P.error([c(e, f"{m}{q}") - c(e, f"{u}{q}") for e in Z])) for u in ("ours", "more")]; print(" | ".join(r) + " |")
    for t, Z in (("64 new", A), ("all 103", E)):
        print(f"\n### Cells, {t}: mean squared error, described\n\n| cell | n | equation | more evidence | " + " | ".join(O[:6]) + " |\n|" + "---|" * 10); G = [("wide", lambda e: T[e["set"]]["wide"]), ("not wide", lambda e: not T[e["set"]]["wide"])] + [(k, lambda e, k=k: T[e["set"]]["tag"] == k) for k in ("sparse", "dense", "unclear", "nls")] + [(k, lambda e, k=k: kind(e) == k) for k in ("linear", "mixed", "nonlinear", "no signal")]
        for k, g in G: S = [e for e in Z if g(e)]; print(f"| {k} | {len(S)} | " + " | ".join(f"{np.mean([c(e, m + '2') for e in S]):.3f}" for m in ["ours", "more", *O[:6]]) + " |") if S else None
    print("\n### Equation worst against ridge, 64 new\n\n| set | kind | equation | ridge | folds worse by > .01 | share of the summed loss made by the worst fold's largest row | without that row, equation - ridge |\n|---|---|---|---|---|---|---|")
    for e in sorted(A, key=lambda e: c(e, "ridge2") - c(e, "ours2"))[:12]: s = sum(e["folds"]); t = max(e["top"]); print(f"| {e['set'][:34]} | {kind(e)} | {e['ours2']:.3g} | {e['ridge2']:.3g} | {sum(q > .01 for q in e['folds'])} of 5 | {t / s if s > 0 else float('nan'):.0%} | {s - t:+.3f} |")
    print("\n### Length, tokens, median over folds then sets\n\n| sets | ours | Operon | PySR | ours shorter than Operon | than PySR |\n|---|---|---|---|---|---|"); [print(f"| {t} | " + " | ".join(f"{np.median([e['len'][m] for e in Z]):.0f}" for m in ("ours", "operon", "pysr")) + f" | {np.mean([e['len']['ours'] < e['len']['operon'] for e in Z]):.0%} | {np.mean([e['len']['ours'] < e['len']['pysr'] for e in Z]):.0%} |") for t, Z in (("64 new", A), ("39 older", F))]
