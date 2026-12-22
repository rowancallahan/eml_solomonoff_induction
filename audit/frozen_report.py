"""Tables for the frozen test: from the stored rows, and from my own refit (results/audit_frozen.jsonl) once complete.  python frozen_report.py"""
import json, os, numpy as np, leads as L, frozen_check as C
R = C.rows(); P = f"{C.ROOT}/results/audit_frozen.jsonl"; Q = [json.loads(l) for l in open(P)] if os.path.exists(P) else []
Q = [q | (dict(my_in=q["mse_in"], my_ex=q["mse_ex"], my_ain=q["mae_in"], my_aex=q["mae_ex"]) if q["cut"] else {}) for q in Q]  # 9 structures are cut at 400 characters: their stored errors
def table(R, right, ks, name):
    A, B = ({r["seed"]: r for r in R if r["arm"] == a} for a in ("base", "new")); S = sorted(A.keys() & B.keys()); rng = np.random.default_rng(1); print(f"\n{name}: {len(S)} draws\n| group | n | right base -> new | gained, lost, p | " + " | ".join(ks) + " |\n|" + "---|" * (4 + len(ks)))
    for g in ("classic", "rand", "wide", "nested", "all", "all, without the crashed draw"):
        T = [s for s in S if (g.startswith("all") or A[s]["group"] == g) and not ("without" in g and s == 771017)]
        if not T: continue
        a, b = (np.array([bool(X[s][right]) for s in T]) for X in (A, B)); w, l = int((b & ~a).sum()), int((a & ~b).sum()); out = []
        for k in ks:
            u, v = (np.array([X[s][k] for s in T], float) for X in (A, B)); i = rng.integers(0, len(T), (20000, len(T))); lo, hi = np.quantile((v - u)[i].mean(1), (.025, .975)); q = 1 - v[i].mean(1) / u[i].mean(1); d = v - u
            out.append(f"{u.mean():.4f} -> {v.mean():.4f} ({1 - v.mean() / u.mean():.0%}, 95% {np.quantile(q, .025):.0%}..{np.quantile(q, .975):.0%}; {(d < -1e-4).sum()}:{(d > 1e-4).sum()}, p {L.signflip([1] * int((d < -1e-4).sum()) + [-1] * int((d > 1e-4).sum())):.2g})")
        print(f"| {g} | {len(T)} | {a.sum()} -> {b.sum()} | +{w} -{l}, p {L.signflip([1] * w + [-1] * l):.3f} | " + " | ".join(out) + " |")
table(R, "right", ("mse_in", "mse_ex", "mae_in", "mae_ex"), "stored rows")
if len(Q) == 400: table(Q, "strict", ("my_in", "my_ex", "my_ain", "my_aex"), "my refit")
