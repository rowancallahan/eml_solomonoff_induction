"""Which of the 60 best scored states of a fit (DUMP of real_late.py) does the finiteness proof pass, by its limit of cells, and what does it cost?   usage: python diag/proof_cap.py CODEDIR DUMP.pkl"""
import sys, time, pickle, numpy as np; sys.path[0] = sys.argv[1]; import model as M, infer as I, bench_unified as U; D = pickle.load(open(sys.argv[2], "rb")); np.seterr(all="ignore")
lo, hi = D["lo"], D["hi"]; S = [M.State(t, tr, l, 0., v) for t, tr, v, l, _ in D["states"]]; E = [e for *_, e in D["states"]]; G = np.random.default_rng(0).uniform(lo, hi, (200_000, len(lo)))
def bad(st):  # on 200,000 random points: not finite, or a denominator / argument that changes sign or leaves its range
    b = np.zeros(len(G), bool)
    for e, th in st.items():
        e = I.frz(e, iter(th))
        for q in M.nodes(e):
            n = M.sub(e, q)
            if n[0] in ("inv", "ln", "sqrt", "div", "eml"): v = M.ev(n[-1], G, None); b |= (v <= 0) if n[0] in ("ln", "sqrt", "eml") else np.sign(v) != np.sign(np.median(v))
    return b.mean()
top = S[:60]; B = [bad(s) for s in top]; print(sys.argv[2].split("/")[-1], "reported %.1f, scored %d; the 60 best: %d leave their range on some of 200,000 random points (real poles), %d on none" % (D["reported"], len(S), sum(b > 0 for b in B), sum(b == 0 for b in B)))
for cap in (2_000, 20_000, 200_000, 1_000_000):
    t = time.time(); ok, T = [], []
    for s in top: u = time.time(); ok.append(all(M.finite(e, lo, hi, th, cap) for e, th in s.items())); T.append(time.time() - u)
    k = next((i for i, o in enumerate(ok) if o), None); print(f"  cap {cap:9,d}: proven {sum(ok)} of 60, first {None if k is None else (k + 1, round(S[k].lp, 1), round(E[k], 4))}, {np.mean(T):.3f} s per state, max {max(T):.2f}; proven though a real pole: {sum(o and b > 0 for o, b in zip(ok, B))}", flush=True)
