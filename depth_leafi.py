"""Exhaustive depth <= 3 scan with leaves {1, x, i} (and {1, x, y, i}): is the target exactly a + Re(b T) (complex b,
identity link) or exp(a + Re(b T)) (log link) for a single tree T?  Lower-bound check for notes/depth_table.md.
Free real constant leaves c are NOT scanned (an exact check would need an optimisation per tree).
usage: python depth_leafi.py > results/depth_leafi.jsonl"""
import json, numpy as np

def trees(leaves, D):
    """All distinct tree values (deduped by value at the sample points) of depth <= D; returns list of (values, string)."""
    S = list(leaves)
    for _ in range(D):
        V = np.array([v for v, _ in S]); new = {}
        with np.errstate(all="ignore"):
            for a, (va, sa) in enumerate(S):
                W = np.exp(va)[None] - np.log(V)
                for b in range(len(S)):
                    w = W[b]
                    if np.isfinite(w).all() and np.abs(w).max() < 1e8:
                        new.setdefault(np.round(w, 9).tobytes(), (w, f"E({sa},{S[b][1]})"))
        old = {np.round(v, 9).tobytes(): (v, s) for v, s in S}; old.update({k: x for k, x in new.items() if k not in old}); S = list(old.values())
    return S

def exact(f, S, tol=1e-9):
    """Best relative residual of f in span_R{1, Re T, Im T} over all T in S; returns (rel, string)."""
    fc = f - f.mean(); best = (np.inf, None)
    for v, s in S:
        M = np.c_[np.ones_like(f), v.real, v.imag]; r = f - M @ np.linalg.lstsq(M, f, rcond=None)[0]
        rel = np.linalg.norm(r) / np.linalg.norm(fc)
        if rel < best[0]: best = (rel, s)
    return best

if __name__ == "__main__":
    rng = np.random.default_rng(0); x = rng.uniform(.2, .95, 25); y = rng.uniform(.5, 2, 25)
    one = (np.ones(25) + 0j, "1")
    T1 = {"sin x": np.sin(x), "cos x": np.cos(x), "e^-x cos x": np.exp(-x) * np.cos(x), "log: Gaussian e^-x^2/2": -x ** 2 / 2,
          "Michaelis-Menten x/(1+x)": x / (1 + x), "log: MM x/(1+x)": np.log(x / (1 + x)), "Hill x^2/(1+x^2)": x ** 2 / (1 + x ** 2),
          "log: relativistic 1/sqrt(1-x^2)": -np.log(1 - x ** 2) / 2}
    T2 = {"log: sqrt(x^2+y^2)": np.log(np.hypot(x, y)), "atan2(y,x)": np.arctan2(y, x), "x^2+y^2": x ** 2 + y ** 2}
    for leaves, tg, D in (([one, (x + 0j, "x"), (1j + 0 * x, "i")], T1, 3), ([one, (x + 0j, "x"), (y + 0j, "y"), (1j + 0 * x, "i")], T2, 3)):
        for d in range(1, D + 1):
            S = trees(leaves, d)
            for name, f in tg.items():
                rel, s = exact(f, S)
                print(json.dumps(dict(leaves=[l[1] for l in leaves], depth=d, n_trees=len(S), target=name, best_rel=float(rel),
                                      exact=bool(rel < 1e-9), tree=s)), flush=True)
