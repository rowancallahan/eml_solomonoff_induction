"""Where a true root is lost by v2's search (notes/prior_mix.md, section 6). usage: python prior_probe.py SEED LIMIT_S > row.jsonl   (DEV draws of prior_mix.py)
Reruns v2 unchanged on the draw (deterministic) with recording on; the row is written at exit, also when the run is cut by time or memory. For the truth's best scoring encoding, per root:
library: in a grammar library of any build | pool: in the pool after the screen | scored: in a state with a stored score | visited: in a state some chain (hot ones too) stood in
B_form: x_j^a * (library tree), a = +-1, 2, 3 | B_rank: its rank in the factor screen of search-additive (top 60 join the pool), on the last build beyond products."""
import prior_mix as M, sys, json, time, signal, atexit, resource, gc, numpy as np
import graph_eml as G, rand_diag as D, bench_rand as BR, bench_unified as BU
REC, VIS, t0 = [], set(), time.time(); L0, B0 = G.library, G.Model.build
def lib(X, vs, level, cap): r = L0(X, vs, level, cap); REC.append(dict(vs=list(vs), level=level, ents=[(e, th, b) for e, th, _, b in r[0]], pool=None)); return r
def bld(m, *a, **k): B0(m, *a, **k); REC[-1].update(m=m, pool=set(m.pt), W=m.W.get(0)); CUR[0] = m
G.library, G.Model.build, CUR = lib, bld, [None]
G.Chain.st = property(lambda s: s._st, lambda s, v: (VIS.add((v.top, v.trees)), s.__dict__.update(_st=v))[0])  # every state any chain stands in
def M_x(vs): return [(o, u) for j in vs for u in (("x", j), ("sq", ("x", j)), ("cube", ("x", j))) for o in ("mul", "div")]
def factors(m, R):  # the screen of search-additive (its session, 2026-12-22): gain of x_j^a * tree beside a linear term in every input of the build; -> {tree: rank among distinct products}
    W, X, vs = R["W"], m.X, R["vs"]; L = np.linalg.qr(np.c_[np.ones(m.N), X[:, vs]] * W.sw[:, None])[0]; r = W.tc - L @ (L.T @ W.tc); R0, Z = W.zz - r @ r, np.c_[r, L]; Mx = M_x(vs); H = [W.sw * G.ev(u, X, None) ** (1 if o == "mul" else -1) for o, u in Mx]; g = []
    for e, th, b in R["ents"]:
        F = G.ev(e, X, iter(th)); A = np.array([F * h for h in H]); d2 = (A * A).sum(1); Q = A @ Z; d = d2 - (Q[:, 1:] ** 2).sum(1); g.append(m.pre(0, R0 + np.where(d > 1e-6 * d2, Q[:, 0] ** 2 / d, 0), len(vs) + 1 + len(th)) - G.LN2 * (b + np.array([G.bits([u], m.p) for _, u in Mx])))
    g = np.nan_to_num(np.array(g), nan=-np.inf); new = {}
    for i, j in (divmod(int(k), len(Mx)) for k in np.argsort(-g, axis=None)[:3000]): (o, u), e = Mx[j], R["ents"][i][0]; e = G.canon((o, u, e) if o == "mul" else (o, e, u)); new.setdefault(e if G.nth(e) else m.rep.get(G.fkey(G.ev(e, m.Pf, None)), e), len(new) + 1)
    return new
vm = lambda: round(int(open("/proc/self/statm").read().split()[0]) * 4096 / 1e9, 2)  # address space, what ulimit -v caps
def report():  # mem_gb: at the cut, after dropping the label tables of the deep move, after dropping its context memo
    secs = round(time.time() - t0, 1); m = CUR[0]; hard = resource.getrlimit(resource.RLIMIT_AS)[1]; resource.setrlimit(resource.RLIMIT_AS, (hard, hard)); mem = [vm()]; nt = G.table.cache_info().currsize; G.table.cache_clear(); gc.collect(); mem.append(vm()); [m.__dict__.pop(k, None) for k in ("gm", "fs")]; gc.collect(); mem.append(vm())
    d = M.draw_dev(seed); assert m, "no build finished"; best = max(m.cache.values(), key=lambda s: s.lp); states = list(m.cache); M2 = G.Model(d["Xt"], d["ft"]); rep = lambda e: e if G.nth(e) else m.rep.get(G.fkey(G.ev(e, m.Pf, None)), e)
    enc = [(t, [rep(G.canon(e)) for e in T]) for t, T in D.truths(d["terms"], d["meta"]["fam"]) if D.exact(M2, t, tuple(sorted(map(G.canon, T), key=repr)))[0] < 1e-6]; S = [m.state(t, [(e, None) for e in T]) for t, T in enc]; j = int(np.argmax([s.lp for s in S])); tr = S[j]; pol = m.polish(tr) if np.isfinite(tr.lp) else tr
    big = [R for R in REC if R["level"] >= 0 and R["pool"]]; last = big[-1] if big else None; F = factors(m, last) if last and len(last["vs"]) <= 12 else {}; rows = []
    memo = {}; cid = lambda e: memo[e] if e in memo else memo.setdefault(e, G.skel(e) if any(q[0] in ("sc", "sh") for q in [G.sub(e, p) for p in G.nodes(e)]) else G.fkey(G.ev(e, m.Pf, None)) or e)  # constant-free trees are compared by value (up to a + b *), others by shape
    has = lambda T, e: any(cid(f) == cid(e) for f in T); FR = {}; [FR.setdefault(cid(e), k) for e, k in F.items()]; ST, VS = ({e for k in Q for e in k[1]} for Q in (states, VIS))
    for e in enc[j][1]:
        T = {l[0] for R in REC for l in R["ents"]}; js = sorted(G.xvars(e)); vis = {v for R in REC for v in R["vs"]} if m.p <= 12 else set(last["vs"]) if last else set()
        BT = {cid(G.canon((o, u, f) if o == "mul" else (o, f, u))) for o, u in M_x(js) for f in (T | {("x", v) for v in js}) if G.xvars(f) <= set(js)}
        rows.append(dict(root=G.show(e), vars_in_stage2=set(js) <= vis, library=e in T, pool=any(R["pool"] and e in R["pool"] for R in REC), scored=has(ST, e), visited=has(VS, e), B_form=cid(e) in BT, B_rank=FR.get(cid(e))))
    BU.emit(dict(d["meta"], probe=3, mem_gb=mem, n_tables=nt, found=BU.check(dict(st=m.polish(best), m=m), d["Xt"], d["ft"], 1e-6)[0], truth=d["truth"], noise=m.noise, end=END[0], secs=secs, map=BU.key(best), map_lp=round(best.lp, 2), gap=round(pol.lp - best.lp, 2), truth_key=BU.key(tr), top=tr.top, stage2_vars=len(last["vs"]) if last else None, builds=[(R["level"], len(R["vs"]), len(R["ents"]), R["pool"] and len(R["pool"])) for R in REC], roots=rows))
END = ["memory or crash"]; seed, lim = int(sys.argv[1]), int(sys.argv[2])
def late(*_): END[0] = "time"; sys.exit(0)
if __name__ == "__main__":
    d = M.draw_dev(seed); n0 = BR.FIT[d["meta"]["noise_family"]]; signal.signal(signal.SIGALRM, late); signal.alarm(lim); atexit.register(report)
    for n in sys.argv[3:] or [n0] + [k for k in ("normal", "lognormal") if k != n0 and n0 != "poisson" and d["y"].min() > 0]: REC.clear(); VIS.clear(); CUR[0] = None; BU.fit1(d["X"], d["y"], n, seed=seed)
    END[0] = "done"; signal.alarm(0)
