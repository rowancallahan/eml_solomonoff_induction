"""Is graph-v2's custom MCMC (graph_eml.run) sampling its own target?  Three posteriors over structures on tiny graphs:
  exact    : enumerate every structure of a finite set S, score it with the model's own target (Model.state: log prior + collapsed log evidence)
  numpyro  : the same posterior as a NumPyro model (discrete sites top, roots; the collapsed score enters as a factor), DiscreteHMCGibbs
  custom   : graph_eml.run (all moves + tempering), with the target truncated to S (structures outside S get evidence 0; MH stays exact)
S = {top} x {multisets of <= KMAX canonical trees with <= OPSMAX operation nodes in total (depth <= 2)}.
Per move: start from exact draws, apply the move a few times, the law must not change (stationarity; needs no mixing, so it localises a wrong MH ratio)."""
import sys, json, time, numpy as np, graph_eml as G
from itertools import combinations_with_replacement as cwr
OPSMAX, KMAX, CHAINS, SWEEPS, BURN, NSTAT, KSTAT = 2, 2, 8, 6000, 200, 20000, 3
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

class Trunc(G.Model):  # the same model with the target truncated to S
    def __init__(s, X, y, noise):
        super().__init__(X, y, noise); s.TR = [e for n in range(OPSMAX + 1) for e in trees(n, s.p)]
        s.S = [key(c) for k in range(KMAX + 1) for c in cwr(s.TR, k) if sum(map(nops, c)) <= OPSMAX]; s.Sset = set(s.S)
    def fit(s, top, trees, th0, tol=1e-9): return super().fit(top, trees, th0, tol) if trees in s.Sset else (-G.INF, None, None)

def tv(p, q): return .5 * np.abs(p - q).sum()
def freq(ix, n): return np.bincount(ix, minlength=n) / len(ix)

def numpyro_post(L, m, seed, chains=4, n=15000):
    """L[top, structure] -> sampled frequencies per chain. Slot model: 2 exchangeable root slots, slot value 0 = no root."""
    import jax, jax.numpy as jnp, numpyro, numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, DiscreteHMCGibbs
    tix = {e: i + 1 for i, e in enumerate(m.TR)}; sid = {s: i for i, s in enumerate(m.S)}; M = len(m.TR) + 1
    code = np.full((M, M), -1); tab = np.full((len(m.tops), M, M), -1e4, np.float32)   # -1e4: not a state (finite, so a random start is valid)
    for s, i in sid.items():
        a, b = ([tix[e] for e in s] + [0, 0])[:2]; code[a, b] = code[b, a] = i
        tab[:, a, b] = tab[:, b, a] = np.maximum(L[:, i] - L.max() - np.log(1 + (a != b)), -1e4)   # a multiset {a, b}, a != b, is two slot assignments
    tab = jnp.array(tab)
    def model():
        top = numpyro.sample("top", dist.Categorical(logits=jnp.zeros(tab.shape[0])))
        with numpyro.plate("roots", 2):
            r = numpyro.sample("r", dist.Categorical(logits=jnp.zeros(M)))
        numpyro.factor("score", tab[top, r[0], r[1]])       # log prior + collapsed log evidence of the structure (top, {r_0, r_1})
        numpyro.sample("u", dist.Normal(0, 1))               # DiscreteHMCGibbs needs one continuous site
    mc = MCMC(DiscreteHMCGibbs(NUTS(model)), num_warmup=500, num_samples=n, num_chains=chains, chain_method="sequential", progress_bar=False)
    mc.run(jax.random.PRNGKey(seed)); z = mc.get_samples(group_by_chain=True)
    ix = np.array(z["top"]) * len(m.S) + code[np.array(z["r"][..., 0]), np.array(z["r"][..., 1])]
    return [freq(c, L.size) for c in ix]

def one(i):
    X, y, noise = data(i); t0 = time.time(); G.Model = Trunc
    m, tr = G.run(X, y, noise, chains=CHAINS, sweeps=SWEEPS, seed=i, init=Trunc(X, y, noise).state(0, [])); t1 = time.time()
    sid = {s: j for j, s in enumerate(m.S)}; nS = len(m.S)
    L = np.array([[m.state(t, [(e, None) for e in s]).lp for s in m.S] for t in m.tops]); P = np.exp(L - L.max()).ravel(); P /= P.sum()   # exact
    assert all(st.trees in sid and np.isfinite(st.lp) for c in tr for st in c[BURN:])
    Fc = [freq(np.array([m.tops.index(st.top) * nS + sid[st.trees] for st in c[BURN:]]), P.size) for c in tr]                            # custom
    t2 = time.time(); Fn = numpyro_post(L, m, i); t3 = time.time()                                                                                                              # numpyro
    rng = np.random.default_rng(i); st0 = rng.choice(P.size, NSTAT, p=P); stat = {}
    null = np.quantile([tv(freq(rng.choice(P.size, NSTAT, p=P), P.size), P) for _ in range(200)], [.5, .99])   # TV of NSTAT exact draws
    for mv in G.MOVES:  # stationarity of each move alone at beta = 1
        end = []
        for a, j in enumerate(st0):
            ch = G.Chain(m.state(m.tops[j // nS], [(e, None) for e in m.S[j % nS]]), 1., (i, a)); ch.mv = mv
            for _ in range(KSTAT): getattr(m, mv)(ch)
            end.append(m.tops.index(ch.st.top) * nS + sid[ch.st.trees])
        stat[mv] = dict(tv=tv(freq(np.array(end), P.size), P), moved=float(np.mean(np.array(end) != st0)))
    o = np.argsort(-P)[:3]; se = lambda F: (np.std(F, 0, ddof=1) / np.sqrt(len(F)))[o].tolist()
    return dict(data=NAMES[i], noise=noise, p=X.shape[1], states=int(P.size), support=int((P > 0).sum()),
                top=[f"{'exp ' if m.tops[j // nS] else ''}{[G.show(e) for e in m.S[j % nS]]}" for j in o], exact=P[o].tolist(),
                custom=np.mean(Fc, 0)[o].tolist(), custom_se=se(Fc), numpyro=np.mean(Fn, 0)[o].tolist(), numpyro_se=se(Fn),
                tv_custom=tv(np.mean(Fc, 0), P), tv_custom_chains=[tv(f, P) for f in Fc], tv_numpyro=tv(np.mean(Fn, 0), P), tv_numpyro_chains=[tv(f, P) for f in Fn],
                stat=stat, stat_null_median_q99=null.tolist(), acc=m.acc, sec_custom=t1 - t0, sec_numpyro=t3 - t2, sec=time.time() - t0)

if __name__ == "__main__":
    import multiprocessing as mp
    ids = [int(a) for a in sys.argv[1:]] or range(5)
    for r in mp.get_context("spawn").Pool(4).imap(one, ids):
        print(json.dumps(r, default=float), flush=True); open("results/sampler_check.jsonl", "a").write(json.dumps(r, default=float) + "\n")
        assert r["tv_custom"] < .02, r["data"]
