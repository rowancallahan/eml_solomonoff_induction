"""One fit, traced: seconds of every stage, and which stage raises the best exact score.   CODE= (a331ec8 or main-next)  VD= (folder of vasst_data.py)  GA=   python diag/lorentz_trace.py KEY SECONDS [w] [starts chains|scan|linear|plain|noicept]
Lines: T seconds stage: what.   "TRUTH" = a state whose roots are the law's own."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
C = os.environ["CODE"]; sys.path[:0] = [C]; import model, infer as I, bench_unified as U; assert I.__file__.startswith(C + "/"); sys.path.append(os.environ["VD"])
import time, numpy as np; from fractions import Fraction; import vasst_data as V; from collections import Counter
key, sec = sys.argv[1], float(sys.argv[2]); kw = dict(w=float(sys.argv[3])) if len(sys.argv) > 3 and sys.argv[3] != "starts" else {}; D = V.paper(key); X, y = D["X"], D["y"]; T0 = time.time(); stack, tot, self_, cnt, best = [], Counter(), Counter(), Counter(), [-np.inf]
f0 = I.G.fmt if hasattr(I, "G") else str; say = lambda *a: print(f"{time.time() - T0:7.1f} {'/'.join(s[0] for s in stack):34}", *a, flush=True)
def timed(o, n, name, loud=False):
    g = getattr(o, n)
    def h(*a, **k):
        t = time.time(); stack.append([name, 0.]); cnt[name] += 1
        if loud: say("start")
        r = g(*a, **k); d = time.time() - t
        if loud: say(f"end, {d:.1f} s, best {best[0]:.1f}")
        tot[name] += d; self_[name] += d - stack.pop()[1]
        if stack: stack[-1][1] += d
        return r
    setattr(o, n, h)
for o, n, name, loud in [(I, "run", "chains", True), (I, "peel", "PEEL", True), (I.Peel, "peel", "beam", True), (I.Peel, "best", "best", False), (I.Peel, "climb", "climb", True), (I.Peel, "pursue", "scan", True), (I.Peel, "clean", "clean", False), (I.Peel, "local", "local", False), (I, "pairs", "pairs", False), (I.Model, "build", "pool", True), (I.Model, "finite", "finite", False), (I.Model, "polish", "polish", False), (I.Peel, "exact", "exact", False), (I, "pick", "pick", False)]:
    if hasattr(o, n): timed(o, n, name, loud)
x = lambda j: ("x", j); m2 = lambda a, b: ("mul", a, b); found = []; LAST = [{x(0), x(2), x(3), ("sin", x(4))}]
def fac(e): return [f for c in e[1:] for f in fac(c)] if e[0] == "mul" else [e]
class All:  # the law: x1 x2 and a product of exactly x1, x3, x4, sin x5
    def __le__(s, S): return repr(I.canon(m2(x(0), x(1)))) in S and any(sorted(map(repr, fac(eval(t)))) == sorted(map(repr, LAST[0])) for t in S)
TRUE = All()
def note(g, w):  # every exact score, from the model (w) or from peel; chains: only the truth is printed
    def h(*a, **k):
        r = g(*a, **k)
        if r is None or not np.isfinite(r.lp): return r
        hit = TRUE <= {repr(I.canon(e)) for e in r.trees}
        if (r.lp > best[0] + 1 and not (stack and stack[0][0] == "chains")) or hit and not found: found.extend([1] * hit); say(("TRUTH " if hit else "") + f"lp {r.lp:.1f} top {r.top}", U.key(r)[:230])
        best[0] = max(best[0], r.lp); return r
    return h
I.Model.score = note(I.Model.score, "model"); I.Peel.exact = note(I.Peel.exact, "peel")
if "starts" in sys.argv:  # every start of the first round improved alone, each with SECONDS; stops at the law
    m = I.Model(X, y, "normal", **kw); m.t_end, m.budget = np.inf, 200; I.run(m, 4, (1.,), seed=0, mv=dict(informed=1.), stop=I.M_STOP, level=I.LIN); b = max(m.cache.values(), key=lambda x: x.lp); vs = tuple(range(m.p)); P = I.Peel(m, vs)
    L = dict(chains=lambda: b, **(dict(scan=P.pursue) if hasattr(P, "pursue") else {}), linear=lambda: P.best(P.peel(rest=[("x", j) for j in vs])), plain=lambda: P.best(P.peel()), noicept=lambda: P.best(P.peel(icpt=False))); name = sys.argv[sys.argv.index("starts") + 1]
    m.t_end = np.inf; st = L[name](); say(f"START {name}: lp {st.lp:.1f}, {len(st.trees)} roots, {sum(len(t) for _, t in st.items())} free constants", U.key(st)[:160]); found.clear(); t = time.time(); m.t_end = t + sec; r = P.climb(st); print(f"RESULT {name}: {'law' if found else 'no law'}, {time.time() - t:.0f} s of climb, lp {r.lp:.1f}, {cnt['exact']} exact fits, {tot['exact'] / cnt['exact']:.3f} s each"); raise SystemExit
print("load", os.getloadavg()[0]); r = U.fit1(X, y, "normal", budget=sec, seed=0, max_gb=8, **kw); say("ANSWER lp", round(float(r["st"].lp), 1), str(r["st"].trees)[:400]); print("RIGHT", U.key(r["st0"]) if hasattr(U, "key") else "")
print("n_scored", r["n_scored"], "expanded", r["expanded"], "sweeps", r["sweeps"]); [print(f"{n:8} calls {cnt[n]:6} total {tot[n]:7.1f} own {self_[n]:7.1f}") for n in sorted(tot, key=lambda n: -self_[n])]
