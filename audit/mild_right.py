"""Independent count of right terms on the sets with mild terms: the equation is a black box, no sympy, no splitting into summands, nothing taken from the grader but its rule and limits.
Right = the equation's values at 600 fresh points are a combination of a constant and the TRUE terms (their inner constants free within the limits: multiplier a quarter, phase .5, offset .1), with every detectable term in it.
usage: FAMILY=.. FROZEN=.. mild_right.py OUT.jsonl ROWS.jsonl ..   (equation arms); then compared with the grader by the caller"""
import os, sys, json, importlib, multiprocessing, numpy as np, family_recount_eval as E; from scipy.optimize import least_squares
F = importlib.import_module(os.environ.get("FAMILY", "family")); TOL = 1e-5; TRIG = dict(sin=np.sin, cos=np.cos); FORMS = getattr(F, "F", None) or importlib.import_module("family").F
def limits(t):  # one number per movable constant of a true term
    if t["kind"] == "lin": return []
    if t["kind"] in TRIG: return [.25 * t["w"], .5]
    return [.25 * t["w"]] if t["kind"] == "decay" else [.1] * len(t["inputs"]) if t["kind"] not in ("satur", "step") else [.1]
def col(t, X, th):
    x = [X[:, j] for j in t["inputs"]]; k = t["kind"]
    if k in TRIG: return TRIG[k]((t["w"] + th[0]) * x[0] + th[1])
    if k == "decay" or k in ("satur", "step"): return FORMS[k](*x, t["w"] + th[0])
    return FORMS[k](*[a + d for a, d in zip(x, th)], t["w"]) if len(th) else FORMS[k](*x, t["w"])
def judge(e, D):
    T = D["meta"]["terms"]; X = D["Xt"][:max(600, 2 * len(T))]; v = E.val(e, X); L = [limits(t) for t in T]; n = np.cumsum([0] + [len(q) for q in L]); lim = np.array([q for l in L for q in l]); sd = D["ft"].std()
    if not np.isfinite(v).all(): return False, "not finite"
    lin = [i for i, q in enumerate(T) if q["kind"] == "lin"]; mil = [i for i, q in enumerate(T) if q["kind"] != "lin"]; A = np.column_stack([np.ones(len(X))] + [col(T[i], X, []) for i in lin]); Q = np.linalg.qr(A)[0]; off = lambda M: M - Q @ (Q.T @ M); v0 = off(v)
    def bent(th):
        with np.errstate(all="ignore"): B = np.column_stack([col(T[i], X, th[n[i]:n[i + 1]]) for i in mil])
        return np.nan_to_num(B, nan=1e6, posinf=1e6, neginf=-1e6)
    def fit(th): B = off(bent(th)); s = B.std(0); s[s == 0] = 1; return th, v0 - B / s @ np.linalg.lstsq(B / s, v0, rcond=None)[0]  # the linear part is projected out once
    scale = max(v.std(), 1e-9 * sd); best = fit(np.zeros(len(lim)))
    if len(lim) and np.abs(best[1]).max() > TOL * scale:
        g = np.random.default_rng(0)
        for z in [np.zeros(len(lim))] + [g.uniform(-.8, .8, len(lim)) * lim for _ in range(6)]:
            q = least_squares(lambda th: fit(th)[1] / scale, z, bounds=(-lim - 1e-12, lim + 1e-12), x_scale=lim, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=80); c = fit(q.x); best = min(best, c, key=lambda q: np.abs(q[1]).max())
            if np.abs(best[1]).max() <= TOL * scale: break
    th, r = best; b = np.linalg.lstsq(np.column_stack([A, bent(th)]), v, rcond=None)[0][1:]; got = np.zeros(len(T), bool); got[lin + mil] = np.abs(b) > 1e-6 * sd
    return bool(np.abs(r).max() <= TOL * max(np.abs(v - v.mean()).max(), 1e-9 * sd) and all(g for g, t in zip(got, T) if t["seen"])), float(np.abs(r).max() / scale)
def one(r):
    if r["status"] != "ok" or r["secs"] > 125: return dict(seed=r["seed"], arm=r["arm"], right=False, why="failed")
    a, w = judge(r["expr"], F.draw(r["seed"])); return dict(seed=r["seed"], arm=r["arm"], right=a, why=w)
if __name__ == "__main__":
    R = [r for p in sys.argv[2:] for r in map(json.loads, open(p)) if not r["arm"].endswith("_own") and any(t["kind"] != "lin" for t in F.draw(r["seed"])["meta"]["terms"])]
    with multiprocessing.Pool(4) as P: open(sys.argv[1], "w").writelines(json.dumps(q) + "\n" for q in P.imap(one, R, chunksize=8))
