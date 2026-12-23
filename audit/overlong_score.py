"""Prior or search?  Scores, in the candidate's own model and without any search: the truth, the printed equation, and the printed equation with terms dropped one by one (best first).  Describes, decides nothing.
usage: BLOCK=dir (block.npz, block_truths.json, new_law_grades.jsonl) DIAG=dir with periodic_diag.py and overlong.py of 286601c, PYTHONPATH = the candidate's checkout: overlong_score.py SEED.."""
import os, sys, json, ast, numpy as np; seeds = [int(s) for s in sys.argv[1:]]; sys.argv = ["x", "x"]; sys.path.append(os.environ["DIAG"])
import periodic_diag as D, infer as I, bench_unified as U; assert "EML_OFF" not in os.environ
size = lambda x: x.top + sum(len(D.M.nodes(e)) + D.M.nth(e) + 1 for e in x.trees)
E = {q["seed"]: q["expr"] for q in map(json.loads, open(os.environ["BLOCK"] + "/new_law_grades.jsonl"))}
for s in seeds:
    X, y = D.data(s); m = I.Model(X, y, "normal"); m.Pf = X; a, c = D.truth(m, s); t = max([a, c], key=lambda x: x.lp); P = I.Peel(m, range(m.p)); T = list(dict.fromkeys(D.roots(D.tree(ast.parse(E[s], mode="eval").body)))); x = m.polish(P.exact(0, T)); assert np.isfinite(t.lp)
    e2 = lambda z: float(((y - U.pred(z, X)) ** 2).mean() / D.T[s]["sd"] ** 2); print(f"\n{s} {D.T[s]['truth']}\n  truth: lp {t.lp:.1f} (evidence {t.lev:.1f}, prior {t.lpr:.1f}) size {size(t)} chi2 {e2(t):.2f}\n  printed: lp {x.lp:.1f} (evidence {x.lev:.1f}, prior {x.lpr:.1f}) size {size(x)} chi2 {e2(x) if np.isfinite(x.lp) else np.nan:.2f}   truth - printed {t.lp - x.lp:+.1f}")
    while len(T) > 1: x, T = max(((P.exact(0, Q), Q) for Q in ([r for r in T if r is not q] for q in T)), key=lambda z: z[0].lp); x = m.polish(x) if np.isfinite(x.lp) else x; print(f"  {len(T)} terms left: lp {x.lp:.1f} size {size(x)}")
