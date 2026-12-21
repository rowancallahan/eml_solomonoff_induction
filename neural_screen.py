"""Root recall on held-out prior tasks: the net's top k vs v2's own screen (rank by its exact-ish single-root score; membership of the <= 900-tree pool). Non-leaf roots only.  python neural_screen.py ARCH... """
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, numpy as np, graph_eml as G, neural_hook as H, prior_data as P; from multiprocessing import get_context
SEEDS = range(P.BASE + 100_000_000, P.BASE + 100_000_250)  # of these, the tasks with p <= 3 and N <= 300 (v2's depth-2 library is slow beyond)
def one(seed):
    X, y, nz, top, R = P.task(seed); p = X.shape[1]
    if p > 3 or len(X) > 300: return []
    m = G.Model(X, y, nz); m.build()
    if top not in m.I: return []
    Tt, _, s1, _ = m.I[top]; o = np.argsort(-s1); rk = {P.shape(m.pt[Tt[j]]): r for r, j in reversed(list(enumerate(o)))}; pool = {P.shape(e) for e in m.pt}
    N = {a: [P.shape(e) for e, _ in H.ask(a, X, y, nz, list(range(p)), 200)[0]] for a in sys.argv[1:]}
    return [(len(R), P.depth(e), sh in pool, rk.get(sh, 10 ** 6), *[N[a].index(sh) if sh in N[a] else 10 ** 6 for a in N]) for e in R if (sh := P.shape(e))[0] and P.depth(e)]
if __name__ == "__main__":
    with get_context("fork").Pool(4) as po: A = np.array([r for rs in po.imap_unordered(one, SEEDS) for r in rs])
    for n, B in (("all", A), ("single root", A[A[:, 0] == 1]), (">1 root", A[A[:, 0] > 1]), ("depth >= 3", A[A[:, 1] >= 3])):
        print(f"{n:12s} n={len(B):4d} | v2 screen in pool {B[:, 2].mean():.2f}, top-1/5/20/40/200", [round(float((B[:, 3] < k).mean()), 2) for k in (1, 5, 20, 40, 200)], *[f"| {a} {[round(float((B[:, 4 + i] < k).mean()), 2) for k in (1, 5, 20, 40, 200)]}, pool or top-40 {((B[:, 2] > 0) | (B[:, 4 + i] < 40)).mean():.2f}" for i, a in enumerate(sys.argv[1:])])
