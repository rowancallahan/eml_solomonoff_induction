"""Is the graph MCMC's failure a search failure or a scoring difference? (notes/single_graph_posterior.md)
For 3 targets the pipeline recovers and graph_eml.py does not: run the benchmarked MCMC, then score hand-built graphs of the
true law under graph_eml's OWN log posterior (lm; constants freed as in bench_unified.fit), restart the chain AT the truth, and
score truth vs the MCMC's answer under the pipeline's score (macro_eml). usage: python single_graph_check.py > results/single_graph_check.jsonl"""
import os, sys, json, subprocess, tempfile
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
tmp = tempfile.mkdtemp(); subprocess.run(f"git archive origin/graph-model graph_eml.py bench_unified.py | tar -x -C {tmp}", shell=True, check=True)
sys.path.insert(0, tmp)
import numpy as np, graph_eml as G, bench_unified as BU, bench_classic as BC, macro_eml as M, wide_eml as W
C = {c: i for i, c in enumerate(G.CONSTS)}; O = {o: i for i, o in enumerate(G.OPS)}; U = {u: i for i, u in enumerate(G.UN)}

def state(g, nodes, root):  # nodes: [(layer slot q, op, (src, un), (src, un))], src = 'x' | constant | ('n', q) | atom name
    op, sl, _ = g.state()
    src = lambda v: g.nc if v == "x" else g.S0 + v[1] if isinstance(v, tuple) else C[v] if v in C else g.nc + g.p + g.names[g.nc + g.p:].index(v)
    for q, o, a, b in nodes: op[q] = O[o]; sl[q] = [(src(a[0]), U[a[1]]), (src(b[0]), U[b[1]])]
    return op, sl, [(src(v), U[u]) for v, u in root]

def lm(X, y, at, fam, nodes, root):  # graph_eml log posterior of a hand-built graph: grid constants, and constants freed (BIC charge)
    g = G.Graph(X, y, atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam); st = state(g, nodes, root); g.set(st); out = g.lm()
    assert np.isfinite(g.P), "invalid graph"
    F, th0, _, _ = BU.evaluator(g, st, at); g.set(st); z = np.log(y) if fam == "lognormal" else y
    if len(th0):
        th, c, mu = BU.lsfit(F, X, z, th0)
        if mu is not None: out = max(out, g.lev(g.yy - np.sum((z - mu) ** 2), len(root)) + g.lm() - g.LL - len(th0) / 2 * np.log(len(y)))
    return float(out), st, g.key(), float(g.lm() - g.LL)

def loglink(X, y, at, root):  # the same roots under a log LINK (Gaussian noise on y, mean exp(a + b root)), which graph_eml lacks:
    g = G.Graph(X, y, atoms=at["A"], abits=at["bits"], names=at["names"]); st = state(g, [], root); g.set(st)  # NLS fit, graph_eml's evidence formula and prior
    F, th0, _, _ = BU.evaluator(g, st, at); g.set(st); th, c, mu = BU.lsfit(F, X, y, th0, log_out=True)
    return float(g.lev(g.yy - np.sum((y - mu) ** 2), len(root)) + g.lm() - g.LL - len(th0) / 2 * np.log(len(y)))

def pipe(lib, X, y, link, names):  # pipeline score of a structure (best constant init per column name)
    lp = W.log_prior(lib["bits"]); best = -np.inf
    ix = [[i for i, c in enumerate(lib["cols"]) if M.showcol(c[0]) == n] for n in names]; assert all(ix), names
    for S in zip(*[i[:8] for i in ix]) if len(set(names)) == len(names) else [(ix[0][j], ix[0][j + 1]) for j in range(len(ix[0]) - 1)]:
        z, _, rss, _ = M.fit([lib["cols"][k][0] for k in S], [lib["cols"][k][1] for k in S], link, X, y)
        s = M.score(rss, len(y), len(z), {}, lp[list(S)].sum()); best = max(best, s if np.isfinite(s) else -np.inf)
    return float(best)

n = lambda q: (("n", q), "id")
CASES = {  # name: truths [(label, family, nodes, roots)] (first: the pipeline's form; second: exact Gaussian-family graph), pipeline (truth, MCMC answer) as (link, column names)
    "allometric 3.4 M^0.75": ([("ln x | lognormal", "lognormal", [], [("x", "ln")]),
                               ("sqrt(x sqrt x) | gaussian", "gaussian", [(0, "mul", ("x", "id"), ("x", "sqrt"))], [(("n", 0), "sqrt")]),
                               ("exp(c ln x) | gaussian", "gaussian", [(0, "mul", (.5, "id"), ("x", "ln"))], [(("n", 0), "exp")])],
                              ("log", ["ln(x1)"]), ("id", ["sqrt(x1)", "x1"])),
    "Michaelis-Menten 2 S/(0.5 + S)": ([("ln(1/x + c) | lognormal", "lognormal", [], [("ln(inv(x1) + c)", "id")]),
                                        ("1/(x + 1/2) | gaussian", "gaussian", [(0, "add", ("x", "id"), (.5, "id"))], [(("n", 0), "inv")])],
                                       ("log", ["ln(inv(x1) + c)"]), ("id", ["ln(x1 + c)", "ln(x1 + c)"])),
    "Arrhenius 5 exp(-4/T)": ([("1/x | lognormal", "lognormal", [], [("x", "inv")]),
                               ("1/eml(4/x, 1) | gaussian", "gaussian", [(0, "div", (2., "sq"), ("x", "id")), (6, "eml", n(0), (1., "id"))], [(("n", 6), "inv")]),
                               ("exp(c/x) | gaussian", "gaussian", [(0, "mul", (.2, "neg"), ("x", "inv"))], [(("n", 0), "exp")])],
                              ("log", ["inv(x1)"]), ("id", ["ln(cube(x1) + c)"])),
}
for name, (truths, ptrue, pmc) in CASES.items():
    X, y, Xg, fg = BC.data(name, .01, 0); at = BU.atoms(X, y); r = BU.fit(X, y, at); lib = M.library(X)
    g = r["g"]; g.set(r["state"])
    row = dict(target=name, mcmc_key=r["key"], mcmc_fam=r["fam"], mcmc_lm=round(r["score"], 1), mcmc_prior=round(g.lm() - g.LL, 1), chains_agree=r["chains_agree"], truth={})
    for lab, fam, nodes, root in truths:
        v, st, key, pr = lm(X, y, at, fam, nodes, root); row["truth"][lab] = (round(v, 1), round(pr, 1))  # (log posterior, log prior)
        if lab == truths[1][0]:  # the exact Gaussian-family graph: restart the sampler at it
            out, tr = G.run(X, y, 20, 1, atoms=at["A"], abits=at["bits"], names=at["names"], fam=fam, init=st)
            row["stay"] = round(float(np.mean([t[1] == key for t in tr[0]])), 2); row["restart_best_lm"] = round(max(d["lm"] for d in out.values()), 1)
    row["search_failure"] = bool(max(v for v, _ in row["truth"].values()) > row["mcmc_lm"])
    row["truth_with_log_link"] = round(loglink(X, y, at, truths[0][3]), 1)
    row["pipeline_truth_minus_mcmc"] = round(pipe(lib, X, y, *ptrue) - pipe(lib, X, y, *pmc), 1)
    print(json.dumps(row), flush=True)
