"""Where is the true form lost?  The laws of laws_rerank.py whose answer is wrong.   python laws_trace.py score BLOCK_DIR RUN_OUT
trace BLOCK_DIR RUN_OUT k/n: today's search again with 5 times the time and a log of every fit: when each part of the true form was first fitted.
score: the true law written with our symbols (several ways, constants free, started at the true constants), scored by today's model on the same data, against the reported equation."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, pickle, time, numpy as np, sympy as sp, model as M, infer; from infer import split
MERGE = False  # sqrt(a) sqrt(b) written as sqrt(a b)
def tree(e, root=False):  # sympy -> frozen tree; numbers become free constants (floats).  root: a factor in front does not matter, nor a number added inside its exp
    if e.is_Symbol: return ("x", int(e.name[1:]) - 1)
    c, r = e.as_coeff_Mul()
    if c != 1 and not e.is_number: t = tree(r, root); return t if root else ("neg", t) if c == -1 else ("sc", t, float(c))
    if e.is_Add:
        c, r = e.as_coeff_Add(); A = sorted(r.args if r.is_Add else [r], key=lambda a: (bool(a.as_coeff_Mul()[0].is_negative), str(a))); t = tree(A[0])
        for a in A[1:]: k, q = a.as_coeff_Mul(); t = ("sub", t, tree(-a)) if k.is_negative else ("add", t, tree(a))
        return ("sh", t, float(c)) if c != 0 else t
    if e.is_Mul:
        h = [a for a in e.args if a.is_Pow and abs(a.exp) == sp.Rational(1, 2)]
        if MERGE and len(h) > 1: q = sp.Dummy(); t = ("sqrt", tree(sp.Mul(*[a ** 2 for a in h]), root)); rest = [a for a in e.args if a not in h]; return t if not rest else ("mul", t, tree(sp.Mul(*rest), root))
        up, down = [a for a in e.args if not (a.is_Pow and a.exp.is_number and a.exp < 0)], [1 / a for a in e.args if a.is_Pow and a.exp.is_number and a.exp < 0]
        def prod(L): t = tree(L[0], root); return t if len(L) == 1 else ("mul", t, prod(L[1:]))
        return ("inv", prod(down)) if not up else prod(up) if not down else ("div", prod(up), prod(down))
    if e.func == sp.exp: a = e.args[0]; a = a - a.as_coeff_Add()[0] if root else a; return ("exp", tree(a))
    if e.func in (sp.log, sp.sin, sp.cos): return ({sp.log: "ln", sp.sin: "sin", sp.cos: "cos"}[e.func], tree(e.args[0]))
    assert e.is_Pow and e.exp.is_number, e; b, p = e.args
    if p < 0: return ("inv", tree(b ** -p, root))
    return {2: ("sq",), 3: ("cube",), sp.Rational(1, 2): ("sqrt",)}[p] + (tree(b, root),) if p != sp.Rational(3, 2) else ("mul", tree(b, root), ("sqrt", tree(b, root)))
def forms(e):  # ways to write the law: roots = the summands
    global MERGE; out = {}
    for MERGE, g in [(q, g) for q in (False, True) for g in (e, sp.expand(e), sp.expand_log(e, force=True), sp.expand(sp.expand_log(e, force=True)), sp.factor_terms(e), sp.together(e), sp.expand_mul(e))]:
        T = [split(tree(a, True)) for a in sp.Add.make_args(g) if not a.is_number]; T = sorted({t: th for t, th in T}.items(), key=lambda z: repr(z[0])); out[tuple(t for t, _ in T)] = [c for _, th in T for c in th]
    return out
def truth(s, T): xs = sp.symbols(f"x1:{T['p'] + 1}", positive=True); e = sp.sympify(T["truth"], locals={str(x): x for x in xs} | dict(square=lambda a: a ** 2)); return e.replace(lambda a: a.is_Float and abs(a - round(a)) < 1e-12, lambda a: sp.Integer(round(a)))
def best(e, X, y, noises):  # -> (lp from the true constants, trees, v, noise, lp from the package's own 4 starts)
    r = []
    for w in noises:
        m = infer.Model(X, y, w)
        for t, th in forms(e).items():
            l, v, _ = m.fit(0, t, np.array(th, float)); q = m.score(0, t); r.append((max(l, q.lev) + q.lpr, t, v if l >= q.lev else q.v, w, q.lp))
    return max(r, key=lambda z: z[0])
def run(s, X, y, w, secs):  # today's search with a log of every fit: (seconds, top, trees, evidence)
    log, t0, old = [], time.time(), M.Model.fit
    def fit(m, top, trees, th0, *a, **k): r = old(m, top, trees, th0, *a, **k); log.append((time.time() - t0, top, tuple(trees), float(r[0]))); return r
    M.Model.fit = fit; m, _ = infer.fast(X, y, w, seed=0, budget=secs, max_gb=3); M.Model.fit = old; return m, log, time.time() - t0
if __name__ == "__main__":
    B, OUT = sys.argv[2:4]; T = {t["seed"]: t for t in json.load(open(B + "/block_truths.json"))}; z = np.load(B + "/block.npz")
    if sys.argv[1] == "score":
        Q = [json.loads(l) for l in open("results/true_sampler/laws_rows.jsonl")]; wrong = sorted(q["seed"] for q in Q if q["arm"] == "today" and not q["right"]); first = {q["seed"]: q for q in Q if q["arm"] == "first right one"}; rows = []
        for s in wrong:
            R = pickle.load(open(f"{OUT}/{s}.pkl", "rb")); w = max(R, key=lambda n: R[n]["logZ"]); X, y = z[f"{s}_X"], z[f"{s}_y"]; b = max(q[2] + q[3] for n in R for q in R[n]["kept"] if q[5]); e = truth(s, T[s]); l, t, v, n, own = best(e, X, y, list(R)); m = infer.Model(X, y, n); r = m.res(0, m.design(t, v[1 + len(t):]) @ v[:1 + len(t)]); fin = bool(m.finite([M.State(0, t, l, 0, v)])); sec = sum(q["secs"] for q in R.values())
            rows.append(dict(seed=s, lead=float(l - b), own=float(own - l), finite=fin, bits=float(M.bits(t, X.shape[1], .5)), trees=repr(t), v=list(map(float, v)), noise=n, secs=round(sec), ranked=first[s]["rank"])); print(s, f"true form {l - b:+.1f} nats against the best", f"own starts {own - l:+.1f}", "" if fin else "NOT finite on the box", f"{rows[-1]['bits']:.0f} bits", f"secs {sec:.0f}", "rank", first[s]["rank"], " + ".join(map(M.show, t)), flush=True)
        json.dump(rows, open(OUT + "/../truth_scores.json", "w")); A = [r for r in rows if r["ranked"] < 0]; print(f"{len(rows)} wrong; right form never among the 60: {len(A)}; of these the score prefers the true form (more than .1 nats): {sum(r['lead'] > .1 for r in A)}")
    else:  # trace BLOCK OUT k/n: the laws whose true form the score prefers but never saw among the best 60
        k, n = map(int, sys.argv[4].split("/")); P = [q for q in json.load(open(OUT + "/../truth_scores.json")) if q["ranked"] < 0 and q["lead"] > .1]
        for q in sorted(P, key=lambda q: q["seed"])[k::n]:
            s = q["seed"]; X, y = z[f"{s}_X"], z[f"{s}_y"]; tr = eval(q["trees"]); m, log, sec = run(s, X, y, q["noise"], 550); sk = lambda e: repr(M.skel(e)); Pf = np.r_[X, np.random.default_rng(0).uniform(X.min(0), X.max(0), (16, X.shape[1]))]
            same = lambda e: infer.fkey(M.ev(e, Pf, None)) if not M.nth(e) else sk(e); seen, full, lps = {}, [], []
            for t, top, trees, l in log:
                f = {same(e) for e in trees}
                for e in trees:
                    for p in M.nodes(e): seen.setdefault(same(M.sub(e, p)), t)
                if not top and {same(e) for e in tr} == f: full.append((t, l))
            miss = [e for e in tr if e[0] != "x"]; best = max(m.finite(), key=lambda x: x.lp); lt = q["lead"]; pool = {same(e) for e in getattr(m, "pt", [])}
            print(json.dumps(dict(seed=s, lead=round(q["lead"], 1), own=round(q["own"], 1), old_secs=q["secs"], secs=round(sec), fits=len(log), truth=" + ".join(map(M.show, tr)), full=[(round(a), round(b + sum(0 for _ in ()), 1)) for a, b in full[:6]], nfull=len(full), terms={M.show(e): dict(fitted=round(seen[same(e)]) if same(e) in seen else None, pool=same(e) in pool, parts={M.show(M.sub(e, p)): round(seen[same(M.sub(e, p))]) if same(M.sub(e, p)) in seen else None for p in M.nodes(e) if p and M.sub(e, p)[0] not in ("x", "1")}) for e in miss}, best=" + ".join(map(M.show, best.trees)), top=best.top, best_lp=best.lp, truth_lp=float(max(M.Model(X, y, q["noise"]).fit(0, tr, np.array(q["v"][1 + len(tr):]))[0], -1e300) + m.lprior(0, tr)))), flush=True)
