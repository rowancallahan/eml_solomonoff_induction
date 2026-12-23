"""Where is the truth in the ranked list at a stated w?   python opt_runnerup.py KIND W DIR ..    GA, SYN, NP.  Share: posterior mass over the saved states (at most 2,000).  Rank: among distinct states."""
import os, sys, glob, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); GA = os.environ["GA"]; sys.path[:0] = [HERE, GA + "/audit", GA]
import numpy as np, model, infer, bench_unified as B, opt_prior as O, opt_run as R; from scipy.special import logsumexp; from multiprocessing import Pool; assert model.__file__.startswith(HERE)
def one(a):
    kind, w, f = a; z = pickle.load(open(f, "rb")); s = z["seed"]; D = getattr(R, "near" if kind == "near" else "law")(s); m = infer.Model(D["X"], D["y"], z["noise"]); q = O.Set(z, m.N, m.p, m.c0); l = q.lp((0., w, 1., 1.)); o = np.argsort(-l, kind="stable"); P = np.exp(l - logsumexp(l)); sh = lambda i: " + ".join(model.show(e) for e in z["states"][i][1])
    r = next((n for n, i in enumerate(o[:200]) if B.check(dict(st=model.State(*z["states"][i]), m=m), D["Xt"], D["ft"], 1e-6)[0]), None)
    return dict(seed=s, N=m.N, changed=int(o[0]) != 0, was=sh(0), now=sh(o[0]), p1=P[o[0]], rank=None if r is None else r + 1, truth=None if r is None else sh(o[r]), pt=0. if r is None else P[o[r]], gap=None if r is None else l[o[0]] - l[o[r]])
if __name__ == "__main__":
    kind, w = sys.argv[1], float(sys.argv[2])
    with Pool(int(os.environ.get("NP", 1))) as P: Q = P.map(one, [(kind, w, f) for d in sys.argv[3:] for f in sorted(glob.glob(d + "/*.pkl"))], chunksize=1)
    print(f"{kind}, w = {w:g}: truth first in {sum(q['rank'] == 1 for q in Q)}, second in {sum(q['rank'] == 2 for q in Q)}, third in {sum(q['rank'] == 3 for q in Q)}, 4th-10th in {sum(q['rank'] is not None and 3 < q['rank'] <= 10 for q in Q)}, later in {sum(q['rank'] is not None and q['rank'] > 10 for q in Q)}, not among the first 200 in {sum(q['rank'] is None for q in Q)} of {len(Q)}")
    print("\n| law | N | answer before | answer now (share) | truth: rank (share), nats behind |\n|---|---|---|---|---|"); [print(f"| {q['seed']} | {q['N']} | {q['was']} | {q['now']} ({q['p1']:.2f}) | " + (f"{q['truth']}: {q['rank']} ({q['pt']:.3f}), {q['gap']:.1f}" if q['rank'] else "not found") + " |") for q in Q if q["changed"]]
