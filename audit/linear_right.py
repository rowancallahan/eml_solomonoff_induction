"""Independent count of right terms on the linear-only sets of TEST 1, without sympy and without the grader: slopes by finite differences.  An answer is right if the equation is linear, uses every detectable input and no input outside the truth.  usage: FROZEN=.. linear_right.py ROWS.jsonl .. (equation arms)"""
import sys, re, json, collections, numpy as np, family as F, family_recount_eval as E
N = collections.Counter()
for r in (json.loads(l) for p in sys.argv[1:] for l in open(p)):
    if r["arm"].endswith("_own") or F.CELL[r["seed"] % 20] != "L": continue
    D = F.draw(r["seed"]); T = [t["inputs"][0] for t in D["meta"]["terms"]]; X, y = D["X"], D["y"]; n, p = X.shape; Z = np.column_stack([np.ones(n), X[:, T]]); C = np.linalg.inv(Z.T @ Z); b = C @ Z.T @ y; s2 = D["meta"]["sd"] ** 2; true = np.array([t["b"] for t in D["meta"]["terms"]])
    seen = {j for j, q, v in zip(T, true, np.diag(C)[1:]) if abs(q) / np.sqrt(s2 * v) > np.sqrt(2 * np.log(p)) + 2}; meta = {t["inputs"][0] for t in D["meta"]["terms"] if t["seen"]}; N["sets with another detectable set", r["arm"]] += seen != meta
    if r["status"] != "ok" or r["secs"] > 125: N[r["arm"]] += 0; continue
    A = D["Xt"][:200]; used = {int(q) - 1 for q in re.findall(r"\bx(\d+)", r["expr"].lower())}; f = lambda M: E.val(r["expr"], M); v = f(A); lin = {}
    for j in used: B = A.copy(); B[:, j] = A[::-1, j]; lin[j] = (f(B) - v, A[::-1, j] - A[:, j])
    ok = np.isfinite(v).all(); s = {j: float(d @ h / (h @ h)) for j, (d, h) in lin.items()}; real = {j for j in used if np.abs(s[j]) * A[:, j].std() > 1e-6 * D["ft"].std() or np.abs(lin[j][0]).max() > 1e-6 * D["ft"].std()}
    flat = ok and all(np.abs(d - s[j] * h).max() < 1e-6 * D["ft"].std() for j, (d, h) in lin.items()); N[r["arm"]] += bool(flat and seen <= real <= set(T))
print({k: v for k, v in N.items() if isinstance(k, str)}); print("detectable sets that differ from the generator's:", sum(v for k, v in N.items() if not isinstance(k, str)))
