"""Recount of the new version on the 103 measured development sets (real-data, notes/real_next.md): errors from the stored predictions, own sums; and new against old by number of rows and inputs, which the note does not show.  usage, in a checkout of real-data: python real_next_check.py $PWD/audit"""
import sys, json, glob, csv, collections, importlib, os, numpy as np; sys.path[:0] = [os.getcwd(), sys.argv[1]]; sys.argv = ["x", "report"]
import posterior as PO; MORE = {e["name"] for e in json.load(open("data/real_sets/more_clean.json"))}; os.environ["OLD"] = "1"; os.environ.pop("MORE", None); R = collections.defaultdict(dict)
for f in glob.glob("results/real_next/*.jsonl"):
    for r in map(json.loads, open(f)): assert r["split"] not in R[r["dataset"]] and r["status"] == "ok"; R[r["dataset"]][r["split"]] = r
assert len(R) == 103 and all(len(v) == 5 for v in R.values()) and len({r["code"] for v in R.values() for r in v.values()}) == 1
import real_new as D, real_cv as C; E, N, P = {}, {}, {}
for more in (0, 1):
    if more: os.environ["MORE"] = "1"; importlib.reload(D)
    for n in (q for q in R if (q in MORE) == bool(more)):
        a = np.zeros(4)
        for s, r in R[n].items():
            X, y, Z, z = C.split(n, s) if n in C.NAMES else D.split(n, s); o = r["out"]; p, q = np.array(o["equation"]["pred"], float), np.array(o["dense"]["pred"], float); assert len(p) == len(z); w = q if o["equation"]["nats"] > 0 else p; b = ((z - y.mean()) ** 2).sum(); g = lambda v: ((v - z) ** 2).sum() if np.isfinite(v).all() else b; a += [g(p), g(w), b, 0]
        E[n] = a[:2] / a[2]; N[n], P[n] = X.shape
old, base = collections.defaultdict(list), {}
for r in csv.DictReader(open("results/real_runs.csv")):
    if r["set"] in R:
        if r["method"] == "ours": old[r["set"]].append(r)
        if r["mse"] and float(r["rel_mse"]): b = float(r["mse"]) / float(r["rel_mse"]); assert abs(base.setdefault((r["set"], r["fold"]), b) / b - 1) < 1e-4, "the training mean's error differs between methods"
lost = sorted({n for n in R for r in old[n] if not r["mse"]})  # folds where the old equation is not finite on held-out rows: count as the training mean, like the new one's
def rel(n):  # stored rows hold mse and mse / mse of the training mean per fold
    w = [len(R[n][f"f{r['fold']}"]["out"]["equation"]["pred"]) for r in old[n]]; assert len(w) == 5; b = [base[n, r["fold"]] for r in old[n]]; return sum(k * (float(r["mse"]) if r["mse"] else v) for k, r, v in zip(w, old[n], b)) / sum(k * v for k, v in zip(w, b))
K = sorted(E); c = lambda v: np.minimum(1, v); new, line, o = c(np.array([E[n][0] for n in K])), c(np.array([E[n][1] for n in K])), c(np.array([rel(n) for n in K])); print("mean error old, new, new with the line", *(round(v.mean(), 4) for v in (o, new, line)))
ci = lambda d: "%+.4f [%+.4f, %+.4f]" % tuple(np.percentile(PO.error(d), [50, 2.5, 97.5])); print("gain over the old equation, 95%", ci(o - new), "| with the line", ci(new - line)); ok = np.array([n not in lost for n in K]); print("sets with a non-finite fold of the old equation", lost, "| gain without them", ci((o - new)[ok])); rows, inp = np.array([N[n] for n in K]), np.array([P[n] for n in K])
for t, m in (("all without those sets", ok), ("rows < 500", rows < 500), ("500 to 999", (rows >= 500) & (rows < 1000)), ("1,000 and more", rows >= 1000), ("500 and more, up to 12 inputs", (rows >= 500) & (inp <= 12)), ("500 and more, up to 12 inputs, without those sets", (rows >= 500) & (inp <= 12) & ok), ("500 and more, more than 12 inputs", (rows >= 500) & (inp > 12))): print(f"| {t} | {m.sum()} sets | {o[m].mean():.3f} -> {new[m].mean():.3f} | gain {ci((o - new)[m]) if m.sum() > 2 else '-'} | worse by > .01: {((new - o)[m] > .01).sum()}, better {((o - new)[m] > .01).sum()} |")
i = np.argsort(o - new); print("largest losses", [(K[j], round(float((o - new)[j]), 3), int(rows[j]), int(inp[j])) for j in i[:5]])
