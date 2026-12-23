"""Round settings of w, and w ~ Beta(a, b) integrated out, on the saved states: family sets, the two guards, hidden mild terms; the other knobs at their present values.   python opt_round.py KIND DIR .. -- SETTING ..    KIND = family | cut1 | cut2 | cut4 | laws | near (SYN);  SETTING = w or beta:a,b;  GA, NP
Beta: w^k_lin (1 - w)^k_sym becomes B(a + k_lin, b + k_sym) / B(a, b); sums to 1 for every (a, b).  Limits of the guards: notes/prior_optimization.md."""
import os, sys, glob, json, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); GA = os.environ["GA"]; sys.path[:0] = [HERE, GA + "/audit", GA]
import numpy as np, model, infer, bench_unified as B, decide as DE, opt_prior as O, opt_run as R, family as F, family_grade as G, posterior as Q; from scipy.special import betaln; from multiprocessing import Pool; assert model.__file__.startswith(HERE)
def lp(q, v):
    if v == "1": return q.lp((0., .5, 1., 1.)) + q.K * np.log(2) + np.where(q.K > q.nx, -np.inf, 0.)  # plain inputs only
    if not v.startswith("beta:"): return q.lp((0., float(v) or O.W0, 1., 1.))
    a, b = map(float, v[5:].split(",")); m = q.K - q.nx; return q.lp((0., .5, 1., 1.)) + q.K * np.log(2) + betaln(a + q.nx, b + m) - betaln(a, b)
def one(a):
    kind, f, V = a; z = pickle.load(open(f, "rb")); s = z["seed"]; D = R.cut(kind, s) if kind[:3] == "cut" else F.draw(s) if kind == "family" else R.near(s) if kind == "near" else R.law(s); m = infer.Model(D["X"], D["y"], z["noise"]); q = O.Set(z, m.N, m.p, m.c0); I = [int(np.argmax(lp(q, v))) for v in V]; assert I[0] == 0; g = {}
    for i in set(I):
        st = model.State(*z["states"][i]); o = dict(seed=s, idx=i, kind=kind, N=m.N, linear_state=bool((q.K == q.nx).any()), eq=" + ".join(model.show(e) for e in st.trees)[:80], K=len(st.trees))
        if kind == "family" or kind[:3] == "cut": g[i] = o | {k: D["meta"][k] for k in ("cell", "p", "N", "k", "noise")} | G.grade(DE.eq(st, m.p, D["X"]), D)
        else: g[i] = o | dict(cell=kind, mse_in=R.capped(B.pred(st, D["Xt"]), D["ft"]), mse_ex=R.capped(B.pred(st, D["Xe"]), D["fe"]), right=bool(B.check(dict(st=st, m=m), D["Xt"], D["ft"], 1e-6)[0]))
    return [g[i] | dict(v=v) for i, v in zip(I, V)]
def loss(a, b, k): z = Q.error(np.array([x[k] for x in a]) - np.array([x[k] for x in b]), Q.TAU["error"]); lo, hi = np.percentile(-z, [10, 90]); return np.mean([x[k] for x in b]) - np.mean([x[k] for x in a]), lo, hi  # loss of b against a, 80% interval
if __name__ == "__main__":
    i = sys.argv.index("--"); kind, dirs, V = sys.argv[1], sys.argv[2:i], ["0"] + sys.argv[i + 1:]
    with Pool(int(os.environ.get("NP", 1))) as P: T = P.map(one, [(kind, f, V) for d in dirs for f in sorted(glob.glob(d + "/*.pkl"))], chunksize=1)
    json.dump(T, open(os.environ.get("OUT", "/dev/null"), "w"), default=float); print(f"{kind}: {len(T)} sets\n| prior | error in range | loss, 80% interval | extrapolation | loss, 80% interval | right | gained / lost | other answer | mild found | false linear / symbolic per L set | false symbolic, others | verdict |\n|" + "---|" * 12); n = len(T); lim = n // 48
    for j, v in enumerate(V):
        a, b = [t[0] for t in T], [t[j] for t in T]; f = lambda k: (lambda z: "{:+.4f} [{:+.4f}, {:+.4f}]".format(*z))(loss(a, b, k)); r = [(x["right"], y["right"]) for x, y in zip(a, b)]; d = sum(y for _, y in r) - sum(x for x, _ in r); fam = kind == "family" or kind[:3] == "cut"; L = [y for y in b if y["cell"] == "L"]; M = [y for y in b if y["cell"] != "L"]
        ok = "" if fam else ("passes" if all(loss(a, b, k)[2] < .01 for k in ("mse_in", "mse_ex")) else "FAILS error") + ("" if d >= -lim else ", FAILS right") + f"; old 2% limit: {np.mean([y['mse_in'] for y in b]) / np.mean([x['mse_in'] for x in a]) - 1:+.1%}, {np.mean([y['mse_ex'] for y in b]) / np.mean([x['mse_ex'] for x in a]) - 1:+.1%}"
        print(f"| {v if float(v[0] == '0' and len(v) == 1) == 0 else 'now .115'} | {np.mean([y['mse_in'] for y in b]):.4f} | {f('mse_in')} | {np.mean([y['mse_ex'] for y in b]):.4f} | {f('mse_ex')} | {sum(y['right'] for y in b)} | {sum(y and not x for x, y in r)} / {sum(x and not y for x, y in r)} | {sum(y['idx'] != 0 for y in b)} | " + (f"{sum(y['mild_found'] for y in b)} of {sum(y['mild'] for y in b)} | {np.mean([y['false'] - y['false_sym'] for y in L]):.2f} / {np.mean([y['false_sym'] for y in L]):.2f} | {np.mean([y['false_sym'] for y in M]):.2f}" if fam else " | | ") + f" | {ok} |")
