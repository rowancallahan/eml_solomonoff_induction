"""Table of results/real_new/*.jsonl with the auditor's error (audit/real_folds.py): squared error over all held-out rows / that of the training means; a failed or non-finite fold counts as the mean. usage: python real_new_report.py [set names]
Main number: mean over sets of the error capped at 1. ours - other: paired over sets, two-sided sign-flip p. Only sets with all five folds of every method listed."""
import sys, json, glob, itertools, collections, numpy as np, real_new as N, real_sets as S, real_folds as F
PARTS = dict(operon=("operon_length", "operon_bic", "operon_mdl"), pysr=("pysr", "pysr_pick"), susier=("susier", "susier_all"), boom=("boom", "boom_all"))
def rows():  # the first file wins (0-*: reruns)
    D = {}; [D.setdefault((r["dataset"], r["split"], r["method"]), r) for f in sorted(glob.glob("results/real_new/*.jsonl")) for r in map(json.loads, open(f)) if r["split"][0] == "f"]; return list(D.values())
def main(sets):
    G = collections.defaultdict(dict); Z = collections.defaultdict(list); sec = collections.defaultdict(list); R = rows()
    for r in R:
        if "host_factor" in r: sec[r["dataset"], r["method"]].append(r["secs_raw"] / r["host_factor"])
        for m in PARTS.get(r["method"], (r["method"],)):
            G[r["dataset"], m][int(r["split"][1])] = np.array(r["out"][m]["pred"]) if r["status"] == "ok" else None
            if r["status"] == "ok": Z[r["dataset"], m].append(r["out"][m].get("size"))
    n_ = [n for n in N.dev() if (not sets or n in sets) and any(k[0] == n for k in G)]; M = [m for m in dict.fromkeys(m for _, m in G) if all(len(G.get((n, m), {})) == 5 for n in n_)]; print("sets", len(n_), "| not complete, left out:", sorted({m for _, m in G} - set(M)))
    E = {(n, m): F.error(n, y, [G[n, m][k] for k in range(5)]) for n in n_ for y in [S.load(n)[1]] for m in M}; c = lambda m: np.array([E[n, m]["capped"] for n in n_])
    def p(d): s = np.array(list(itertools.product((1, -1), repeat=len(d)))) if len(d) < 15 else np.random.default_rng(0).choice((1, -1), (100000, len(d))); return float((np.abs(s @ d) >= abs(d.sum()) - 1e-12).mean())
    M.sort(key=lambda m: c(m).mean()); print("\n| method | mean of capped errors | median | sets worse than the mean | failed folds | ours - it | p | ours better / worse by > .02 |\n|---|---|---|---|---|---|---|---|")
    for m in M: d = c("ours") - c(m); r = np.array([E[n, m]["rel"] for n in n_]); print(f"| {m} | {c(m).mean():.3f} | {np.median(r):.3f} | {(r > 1).sum()} | {sum(E[n, m]['failed'] for n in n_)} | {d.mean():+.3f} | {p(d) if m != 'ours' else 1:.2f} | {(d < -.02).sum()} / {(d > .02).sum()} |")
    print("\nError per set (terms or nodes kept, mean over folds)\n\n| set | " + " | ".join(M) + " |\n|---|" + "---|" * len(M)); q = lambda n, m: "" if not (z := [v for v in Z[n, m] if v is not None]) else f" ({np.mean(z):.0f})"
    for n in n_: print(f"| {n} | " + " | ".join(f"{E[n, m]['rel']:.3f}{q(n, m)}" for m in M) + " |")
    g = {n: max((r["out"]["ours"]["rss_gb"] for r in R if r["dataset"] == n and r["method"] == "ours" and r["status"] == "ok"), default=0) for n in n_}; print("\nPeak memory of our fits, GB:", g); print("Not ok:", [(r["dataset"], r["split"], r["method"], r["status"], r.get("err", "")[-120:]) for r in R if r["status"] != "ok"])
if __name__ == "__main__": main(sys.argv[1:])
