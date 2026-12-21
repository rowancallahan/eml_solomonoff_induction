"""Does graph-v2's custom MCMC (graph_eml moves + deep_moves.py) sample its own posterior?  Three answers on tiny graphs:
  exact    : every structure of a finite set S scored by graph_eml (log prior + collapsed log evidence); the same by enumerating the NumPyro model (tiny_numpyro.py)
  numpyro  : DiscreteHMCGibbs on tiny_numpyro.model
  custom   : graph_eml.run with all 9 moves + tempering, target truncated to S (evidence 0 outside S: MH stays exact on S)
S = {top} x {multisets of <= KMAX canonical trees with <= OPSMAX operation nodes in total (depth <= 2)}. The target on S is fixed before the run (every state fitted
from the grid starts after the pool is built), so it does not depend on visiting order.
Per move: NSTAT starts drawn from the exact posterior, one step of that move alone. (a) the end points must have the exact law (stationarity);
(b) detailed balance: pi(x) P(x, y) = pi(y) P(y, x)  <=>  E #(x -> y) = E #(y -> x); conditional on n = #(x->y) + #(y->x) it is Binomial(n, 1/2): chi2 with exact moments."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, time, numpy as np, graph_eml as G, deep_moves as D, tiny_numpyro as TN
from itertools import combinations_with_replacement as cwr
from scipy.stats import binomtest
OPSMAX, KMAX, CHAINS, SWEEPS, BURN, NSTAT = 2, 2, 8, int(os.environ.get("SWEEPS", 3000)), 100, int(os.environ.get("NSTAT", 200000))
NAMES = ["linear", "exp", "product", "powerlaw", "counts"]

def data(i):
    r = np.random.default_rng(i); N = 30
    if i == 0: X = r.uniform(-2, 2, (N, 1)); return X, 1 + 2 * X[:, 0] + 2.5 * r.normal(size=N), "normal"
    if i == 1: X = r.uniform(.5, 3, (N, 1)); return X, np.exp(.7 * X[:, 0]) + .3 * r.normal(size=N), "normal"
    if i == 2: X = r.uniform(.5, 3, (N, 2)); return X, X[:, 0] * X[:, 1] + 1.5 * r.normal(size=N), "normal"
    if i == 3: X = r.uniform(.5, 3, (N, 1)); return X, 2 * X[:, 0] ** 1.5 * np.exp(.4 * r.normal(size=N)), "lognormal"
    X = r.uniform(.5, 3, (N, 1)); return X, r.poisson(np.exp(.5 + .8 * X[:, 0])).astype(float), "poisson"

def trees(n, p):  # canonical trees with exactly n operation nodes
    if n == 0: return [("x", j) for j in range(p)] + [("1",)]
    out = [(o, t) for o in [*G.U, "sc", "sh"] for t in trees(n - 1, p)] + [(o, a, b) for o in G.B for i in range(n) for a in trees(i, p) for b in trees(n - 1 - i, p)]
    return list(dict.fromkeys(map(G.canon, out)))
nops = lambda e: (e[0] not in ("x", "1")) + sum(nops(c) for c in G.kids(e))
key = lambda ts: tuple(sorted(ts, key=repr))   # the canonical multiset, as graph_eml stores it

class Trunc(G.Model):  # the same model, target truncated to S and fixed right after the pool is built
    def __init__(s, X, y, noise):
        super().__init__(X, y, noise); s.TR = [e for n in range(OPSMAX + 1) for e in trees(n, s.p)]
        s.S = [key(c) for k in range(KMAX + 1) for c in cwr(s.TR, k) if sum(map(nops, c)) <= OPSMAX]; s.Sset = set(s.S)
    def fit(s, top, trees, th0, tol=1e-9): return super().fit(top, trees, th0, tol) if trees in s.Sset else (-G.INF, None, None)
    def build(s, **kw):
        super().build(**kw); old, s.cache = s.cache, {}
        for t in s.tops:
            for c in s.S: s.state(t, [(e, None) for e in c])
        s.order = max([abs(v.lp - s.cache[k].lp) for k, v in old.items() if k in s.cache and np.isfinite(v.lp) and np.isfinite(s.cache[k].lp)] or [0])  # same structure, other start (build's)

def tv(p, q): return .5 * np.abs(p - q).sum()
def freq(ix, n): return np.bincount(ix, minlength=n) / len(ix)

def dbtest(a, b, n):  # transitions a[i] -> b[i] from pi-draws a: chi2 of #(x->y) vs #(y->x) over moved pairs, z-score with exact conditional moments; worst pair p-value
    mv = a != b; lo, hi = np.minimum(a, b)[mv], np.maximum(a, b)[mv]; pair, inv = np.unique(lo * n + hi, return_inverse=True)
    up = np.bincount(inv, weights=(a[mv] < b[mv])); tot = np.bincount(inv); stat = (2 * up - tot) ** 2 / tot
    w = np.argmax(np.abs(2 * up - tot) / np.sqrt(tot)) if len(tot) else 0
    return dict(pairs=len(tot), moved=float(mv.mean()), z=float((stat.sum() - len(tot)) / np.sqrt(max((2 - 2 / tot).sum(), 1e-12))) if len(tot) else 0.,
                worst_p=float(binomtest(int(up[w]), int(tot[w])).pvalue) if len(tot) else 1., worst=[int(up[w]), int(tot[w] - up[w])] if len(tot) else [])

def one(i):
    X, y, noise = data(i); t0 = time.time(); G.Model = Trunc
    m, tr = G.run(X, y, noise, chains=CHAINS, sweeps=SWEEPS, seed=i, mv=D.MOVES); t1 = time.time()
    sid = {s: j for j, s in enumerate(m.S)}; nS = len(m.S); ix = lambda st: m.tops.index(st.top) * nS + sid[st.trees]
    L = np.array([[m.cache[t, s].lp for s in m.S] for t in m.tops]); P = np.exp(L - L.max()).ravel(); P /= P.sum()                                      # exact (graph_eml)
    assert all(st.trees in sid and np.isfinite(st.lp) for c in tr for st in c[BURN:])
    Fc = [freq(np.array([ix(st) for st in c[BURN:]]), P.size) for c in tr]                                                                                 # custom
    tix = {e: j for j, e in enumerate(m.TR, 1)}; slots = lambda s: ([tix[e] for e in s] + [0, 0])[:2]
    A = TN.arrays(m, m.TR, {t: {tuple(slots(s)): m.cache[t, s].lev for s in m.S if np.isfinite(m.cache[t, s].lev)} for t in m.tops})
    nclosed = 0
    for t in m.tops:  # the NumPyro prior equals graph_eml's on every state; its closed-form evidence equals graph_eml's LM / SVD value where both apply
        a, b = np.array([slots(s) for s in m.S]).T; lpr = np.array(TN.jax.vmap(lambda a, b: TN.lprior(A, t, a, b))(a, b)); ok = np.isfinite(L[m.tops.index(t)]); assert np.abs(lpr - [m.cache[t, s].lpr for s in m.S])[ok].max() < 1e-9  # (a repeated constant-free root is shared in the DAG code; never a state: rank 1)
        cl = np.array(TN.jax.vmap(lambda a, b: TN.closed(A, t, a, b))(a, b)) & np.isfinite(L[m.tops.index(t)]); lc = np.array(TN.jax.vmap(lambda a, b: TN.lev_closed(A, a, b))(a[cl], b[cl]))
        assert np.abs(lc - [m.cache[t, s].lev for s, c in zip(m.S, cl) if c]).max(initial=0) < 1e-6; nclosed += int(cl.sum())
    E = TN.enumerate_all(A); code = np.array([[m.tops.index(t) * nS + sid[s] for s in m.S] for t in m.tops]); Pn = np.zeros(P.size)                    # exact (NumPyro)
    for t in m.tops:
        for s in m.S: a, b = slots(s); Pn[m.tops.index(t) * nS + sid[s]] = np.logaddexp(E[t, a, b], E[t, b, a]) if a != b else E[t, a, b]
    Pn = np.exp(Pn - Pn.max()); Pn /= Pn.sum(); assert np.isneginf(E[[t for t in (0, 1) if t not in m.tops]]).all(); tv_enum = tv(Pn, P); assert tv_enum < 1e-9, tv_enum
    t2 = time.time(); top, r = TN.run(A, i); t3 = time.time(); cell = {(t, *slots(s)): m.tops.index(t) * nS + sid[s] for t in m.tops for s in m.S}            # numpyro
    cell |= {(t, b, a): j for (t, a, b), j in list(cell.items())}; Fn = [freq(np.array([cell[int(t), int(a), int(b)] for t, (a, b) in zip(tc, rc)]), P.size) for tc, rc in zip(top, r)]
    rng = np.random.default_rng(i); st0 = rng.choice(P.size, NSTAT, p=P); stat = {}
    null = np.quantile([tv(freq(rng.choice(P.size, NSTAT, p=P), P.size), P) for _ in range(200)], [.5, .99])   # TV of NSTAT exact draws
    nchain = len(tr[0]) - BURN; nullc = np.median([tv(freq(rng.choice(P.size, nchain * CHAINS, p=P), P.size), P) for _ in range(50)])
    for mv in D.MOVES:  # each move alone, one step from an exact draw, beta = 1
        end, ts = [], time.time()
        for a, j in enumerate(st0):
            ch = G.Chain(m.cache[m.tops[j // nS], m.S[j % nS]], 1., (i, a, len(mv))); ch.mv = mv; getattr(m, mv)(ch); end.append(ix(ch.st))
        end = np.array(end); stat[mv] = dict(tv=tv(freq(end, P.size), P), **dbtest(st0, end, P.size), sec=time.time() - ts)
    o = np.argsort(-P)[:3]; se = lambda F: (np.std(F, 0, ddof=1) / np.sqrt(len(F)))[o].tolist()
    return dict(data=NAMES[i], noise=noise, p=X.shape[1], states=int(P.size), support=int((P > 0).sum()), n_eff_states=float(1 / (P ** 2).sum()), closed_form_states=nclosed,
                order_effect_max_dlp=m.order, tv_enum_numpyro_vs_graph_eml=tv_enum,
                top=[f"{'exp ' if m.tops[j // nS] else ''}{[G.show(e) for e in m.S[j % nS]]}" for j in o], exact=P[o].tolist(),
                custom=np.mean(Fc, 0)[o].tolist(), custom_se=se(Fc), numpyro=np.mean(Fn, 0)[o].tolist(), numpyro_se=se(Fn),
                tv_custom=tv(np.mean(Fc, 0), P), tv_custom_chains=[tv(f, P) for f in Fc], tv_iid_same_n=float(nullc),
                tv_numpyro=tv(np.mean(Fn, 0), P), tv_numpyro_chains=[tv(f, P) for f in Fn],
                stat=stat, stat_null_tv_median_q99=null.tolist(), acc=m.acc, sec_custom=t1 - t0, sec_numpyro=t3 - t2, sec=time.time() - t0)

if __name__ == "__main__":
    import multiprocessing as mp
    ids = [int(a) for a in sys.argv[1:]] or range(5)
    for r in mp.get_context("spawn").Pool(min(4, len(ids))).imap(one, ids):
        print(json.dumps(r, default=float), flush=True); open("results/sampler_check.jsonl", "a").write(json.dumps(r, default=float) + "\n")
