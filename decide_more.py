"""python decide_more.py ROWS.jsonl STATES_DIR OUT.jsonl : from the saved states of decide.py (GA as there).
avg: corrected; at every test point the average over the states finite there (before: one undefined state of weight 1e-26 made the average NaN, which was counted as error 1).
half: median probability model (Barbieri, Berger 2004): the roots with posterior probability > 1/2 among the 400 best states of the more probable output form, constants refitted.  Second variant of the answer, defined AFTER the results of proj were seen."""
import os, sys, json, pickle, decide as DE, loss as L, numpy as np; from scipy.special import logsumexp; from multiprocessing import Pool
def one(a):
    r, d = a; z = pickle.load(open(f"{d}/{r['seed']}.pkl", "rb")); D = L.F.draw(r["seed"]); f, C = D["ft"], z["states"]; w = np.array([c[2] + c[3] for c in C]); w = np.exp(w - logsumexp(w)); P = z["Pt"].astype(float); ok = np.isfinite(P)
    r["avg"] = min(1., float(np.mean((w @ np.where(ok, P, 0) / (w @ ok) - f) ** 2) / f.var())); assert np.isfinite(r["avg"]); top = int(sum(q for q, c in zip(w, C) if c[0]) > .5); pip, th = {}, {}
    for q, c in zip(w, C):
        if c[0] == top:  # best state first: the start of a root's constants is their value there
            [th.setdefault(e, t) for e, t in L.model.State(c[0], c[1], c[2], c[3], c[4]).items()]; [pip.__setitem__(e, pip.get(e, 0) + q) for e in set(c[1])]
    m = L.infer.Model(D["X"], D["y"], z["noise"]); T = tuple(sorted((e for e, q in pip.items() if q > .5), key=repr)); l, v, _ = m.fit(top, T, np.array([t for e in T for t in th[e]], float)); assert l > -np.inf, (r["seed"], T); st = L.model.State(top, T, l, m.lprior(top, T), v); e = DE.eq(st, r["p"], D["X"]); g = L.FG.grade(e, D)
    return r | dict(half=g["mse_in"], half_ae=g["mae_in"], half_right=g["right"], half_vars=g["variables"], half_found=g["found"], half_false=g["false"], half_roots=len(st.trees), half_eq=e, half_K=sum(bool(t.free_symbols) for t in L.FG.summands(DE.sp.sympify(e, locals={f"x{j + 1}": DE.sp.Symbol(f"x{j + 1}", real=True) for j in range(r["p"])}))))
if __name__ == "__main__":
    with Pool(4) as P: Q = P.map(one, [(json.loads(l), sys.argv[2]) for l in open(sys.argv[1])], chunksize=1)
    open(sys.argv[3], "w").write("".join(json.dumps(q, default=float) + "\n" for q in Q))
