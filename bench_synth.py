"""Paired test of the search move (branch synthesis).  Groups and seeds, written before any run; development 750,000-759,999, frozen test 770,000-779,999:
  classic  +0..59      bench_rand.rand_classic          rand  +1000..1059  bench_rand.sim_rand
  wide     +2000..2059 p in (100, 500, 1000), N in (50, 100, 200), normal noise, sd(f) / sd(noise) in (2, 5, 10); kind = seed mod 4:
           lin: 1-5 linear terms, x ~ N(0, 1) | pair: 1-3 linear terms + one product (x ~ N(0, 1)) or one ratio (x ~ U(.5, 3)) of two other inputs | one: one u(x_j), u in ln, exp(-x), 1/x, x^2, sqrt, x/(1+x), sin(2x), x ~ U(.5, 3) | law: a classic law + irrelevant inputs U(.5, 3)
  nested   +3000..3019 b h(sum of 2-4 terms c x_j^a, one of them may be a product) + c, h in sqrt, 1/, ln, sq, exp(-.); p = inputs + 0..3 irrelevant, N in (100, 300, 1000), sd ratio in (5, 10, 20), x ~ U(.5, 3)
usage: python bench_synth.py frozen COMMIT k/n | one ARM_DIR SEED BUDGET | run ARM NAME OFFSET GROUPS N [HOST]   (NAME -> results/synth_NAME.jsonl; budget = .92 x 120 x HOST seconds per draw, 4 processes)
mse / mae: error of the ONE reported equation against the noiseless f, relative to the training median, capped at 1 (no answer = 1); in: the box, ex: beyond it."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
HERE = os.path.dirname(os.path.abspath(__file__)); GR = dict(classic=(0, 60), rand=(1000, 60), wide=(2000, 60), nested=(3000, 20), long=(4000, 40))
UN = {"ln": np.log, "exp(-)": lambda x: np.exp(-x), "inv": lambda x: 1 / x, "sq": np.square, "sqrt": np.sqrt, "x/(1+x)": lambda x: x / (1 + x), "sin2": lambda x: np.sin(2 * x)}
H = {"sqrt": np.sqrt, "inv": lambda g: 1 / g, "ln": np.log, "sq": np.square, "exp(-)": lambda g: np.exp(-g)}
def finish(rng, f, X, Xt, Xe, snr, truth, meta): F = f(X); y = F + F.std() / snr * rng.standard_normal(len(X)); assert np.isfinite(y).all(); return dict(X=X, y=y, Xt=Xt, Xe=Xe, ft=f(Xt), fe=f(Xe), truth=truth, noise="normal", lim=None, meta=dict(meta, N=len(X), p=X.shape[1], snr=float(snr)))
def wide(seed):
    import bench_classic as BC
    rng = np.random.default_rng([seed, 5]); p, N, snr, kind = int(rng.choice((100, 500, 1000))), int(rng.choice((50, 100, 200))), rng.choice((2, 5, 10)), ("lin", "pair", "one", "law")[seed % 4]; J = rng.permutation(p); co = lambda k: rng.choice([-1, 1], k) * rng.uniform(.5, 2, k)
    if kind in ("lin", "pair"):
        k = int(rng.integers(1, 6 if kind == "lin" else 4)); c = co(k); i, j = J[k:k + 2]; d = co(1)[0] * 1.5; op = "" if kind == "lin" else str(rng.choice(["*", "/"])); f = lambda X: 1 + X[:, J[:k]] @ c + (0 if not op else d * (X[:, i] * X[:, j] if op == "*" else X[:, i] / X[:, j]))
        s = " + ".join(f"{a:.3g}*x{b + 1}" for a, b in zip(c, J)) + (f" + {d:.3g}*x{i + 1}{op}x{j + 1}" if op else ""); normal = op != "/"
    elif kind == "one": u = str(rng.choice(list(UN))); d = 2 * co(1)[0]; f = lambda X: 1 + d * UN[u](X[:, J[0]]); s = f"{d:.3g}*{u}(x{J[0] + 1})"; normal = False
    else: s = list(BC.T)[rng.integers(len(BC.T))]; _, g, box = BC.T[s]; q = J[:len(box)]; f = lambda X: g(*X[:, q].T); normal = False
    lo, hi = np.full(p, .5), np.full(p, 3.)
    if kind == "law": lo[q], hi[q] = np.array(box, float).T; s = f"{s} on x{(q + 1).tolist()}"
    U = (lambda n, e: rng.standard_normal((n, p)) * (1.5 if e else 1)) if normal else (lambda n, e: rng.uniform(hi, hi + .4 * (hi - lo), (n, p)) if e else rng.uniform(lo, hi, (n, p)))
    return finish(rng, f, U(N, 0), U(1000, 0), U(1000, 1), snr, s, dict(group="wide", kind=kind, seed=seed))
def nested(seed):
    rng = np.random.default_rng([seed, 6]); k = int(rng.integers(2, 5)); p = k + int(rng.integers(0, 4)); N, snr, h = int(rng.choice((100, 300, 1000))), rng.choice((5, 10, 20)), str(rng.choice(list(H))); J = rng.permutation(p)[:k]; a = rng.choice([-1, 1, 1, 2, 2, 3], k); c = rng.uniform(.5, 2, k) * (.3 if h == "exp(-)" else 1); pr = bool(rng.random() < .4); b, s0 = rng.choice([-1, 1]) * rng.uniform(1, 4), rng.uniform(-2, 2) * (rng.random() < .5)
    T = lambda X: (X[:, J] ** a * c) * (np.where(np.arange(k) == 0, X[:, J[1]][:, None], 1) if pr else 1); f = lambda X: s0 + b * H[h](T(X).sum(1)); s = f"{s0:.3g} + {b:.3g}*{h}(" + " + ".join(f"{c[i]:.3g}*x{J[i] + 1}^{a[i]}" + (f"*x{J[1] + 1}" if pr and i == 0 else "") for i in range(k)) + ")"
    U = lambda n, lo, hi: rng.uniform(lo, hi, (n, p)); return finish(rng, f, U(N, .5, 3), U(1000, .5, 3), U(1000, 3, 4), snr, s, dict(group="nested", kind=h, seed=seed, k=k))
def long(seed):  # development only (+4000): b1 (product of 4-5 factors, one of them a function or a ratio of sums) + b2 (another product of 2-3), noise 0 (even seeds) or 1% (odd)
    rng = np.random.default_rng([seed, 7]); p, N = int(rng.integers(4, 9)), int(rng.choice((200, 1000))); J = rng.permutation(p); k = int(rng.integers(3, 5)) if p > 4 else 3; a = rng.choice([1, 1, 1, -1, 2], k); x = J[k % p]; y, z = J[0], J[(k + 1) % p]; kind = str(rng.choice(["sin", "cos", "exp(-)", "ln1", "ratio"])); b = rng.uniform(.5, 3, 2) * rng.choice([-1, 1], 2); K = rng.permutation(p)[:rng.integers(2, 4)]
    g = {"sin": lambda X: np.sin(X[:, x]), "cos": lambda X: np.cos(X[:, x]), "exp(-)": lambda X: np.exp(-X[:, x]), "ln1": lambda X: np.log(1 + X[:, x]), "ratio": lambda X: (X[:, x] + X[:, y]) / (X[:, z] + X[:, y])}[kind]
    f = lambda X: b[0] * (X[:, J[:k]] ** a).prod(1) * g(X) + b[1] * X[:, K].prod(1); s = f"{b[0]:.3g}*" + "*".join(f"x{j + 1}^{e}" for j, e in zip(J, a)) + f"*{kind}(x{x + 1}{f',x{y + 1},x{z + 1}' if kind == 'ratio' else ''}) + {b[1]:.3g}*" + "*".join(f"x{j + 1}" for j in K); U = lambda n, lo, hi: rng.uniform(lo, hi, (n, p))
    return finish(rng, f, U(N, .5, 3), U(1000, .5, 3), U(1000, 3, 4), 100 if seed % 2 else 1e12, s, dict(group="long", kind=kind, seed=seed))
def data(seed):
    o = seed % 10000; assert o < 4000 or seed < 760000
    if o >= 4000: return long(seed)
    if o >= 2000: return (wide if o < 3000 else nested)(seed)
    import bench_rand as BR; D = (BR.rand_classic if o < 1000 else BR.sim_rand)(seed); D["noise"] = BR.FIT[D["meta"]["noise_family"]]; D["lim"] = (lambda top: BR.nroots(D["terms"], top)) if D["meta"]["fam"] != "law" else None; D["meta"] |= dict(group="classic" if o < 1000 else "rand", kind=D["meta"]["fam"]); return D
def one(seed, B):
    import graph_eml as G, bench_unified as U; assert G.__file__.startswith(sys.path[0]), G.__file__; D = data(seed); t = time.time(); g, d = U.fit(D["X"], D["y"], D["noise"], seed=seed, budget=B, max_gb=3); t = time.time() - t; st = d["st"]; med = np.median(D["y"]); out = {}
    for n, Z, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
        pr = U.pred(st, Z); k = np.isfinite(f); bad = not np.isfinite(pr[k]).all(); m = np.abs(pr[k] - f[k]), np.abs(med - f[k]); out |= {"mse_" + n: 1. if bad else min(1., float((m[0] ** 2).mean() / (m[1] ** 2).mean())), "mae_" + n: 1. if bad else min(1., float(m[0].mean() / m[1].mean()))}
    ok, info = U.check(d, D["Xt"], D["ft"], 1e-6); right = bool(ok and (D["lim"] is None or len(st.trees) <= D["lim"](st.top))); print(json.dumps(dict(D["meta"], truth=D["truth"], key=U.key(st)[:400], noise=D["noise"], rule_noise=d["noise"], right=right, func=bool(ok), numeric=bool(info and info["maxerr"] < .01), lp=round(float(st.lp), 2), size=sum(len(G.nodes(e)) for e in st.trees) + len(st.trees) + st.top, K=len(st.trees), trace=getattr(d["m"], "trace", None), secs=round(t, 1), status="ok", **out), default=lambda o: o.item()), flush=True)
def run(arm, name, off, groups, n, F=1.43):
    f = f"{HERE}/results/synth_{name}.jsonl"; done = {json.loads(l)["seed"] for l in open(f)} if os.path.exists(f) else set(); B = .92 * 120 * float(F); J = [int(off) + GR[g][0] + i for i in range(int(n)) for g in groups.split(",") if i < GR[g][1]]
    with ThreadPool(4) as P: [print(s, flush=True) for s in P.imap_unordered(lambda s: (s, draw1(arm, s, B, f, {})), [s for s in J if s not in done])]
def frozen(new, part, base="39e780c"):  # python bench_synth.py frozen COMMIT k/n: the frozen test on one host, every draw with both arms back to back in the same worker (order alternating); prints no result
    W = "/tmp/synth_arms"; k, n = map(int, part.split("/")); f = f"{HERE}/results/synth_frozen_{k}.jsonl"; git = lambda *a: subprocess.run(["git", "-C", HERE, *a], check=True, capture_output=True)
    for a, c in (("base", base), ("new", new)):
        if not os.path.exists(f"{W}/{a}"): git("worktree", "add", "--detach", f"{W}/{a}", c)
        assert subprocess.check_output(["git", "-C", f"{W}/{a}", "rev-parse", "HEAD"], text=True).startswith(c) and not subprocess.check_output(["git", "-C", f"{W}/{a}", "status", "--porcelain", "-uno"], text=True)
    ref = lambda _: (time.time(), subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=f"{W}/base", check=True, capture_output=True), time.time())
    J = [770000 + o + i for g, (o, c) in GR.items() if g != "long" for i in range(c)]; assert len(J) == 200; J = J[k::n]; done = {(r["seed"], r["arm"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    with ThreadPool(4) as P:
        F = float(np.median([b - a for a, _, b in P.map(ref, range(4), chunksize=1)])) / 20.3; B = .92 * 120 * F; print("host factor", round(F, 3), len(J), "draws", flush=True)
        for s, st in P.imap_unordered(lambda s: (s, [draw1(f"{W}/{a}", s, B, f, dict(arm=a, F=round(F, 3))) for a in (("base", "new") if (s // n) % 2 else ("new", "base")) if (s, a) not in done]), J, chunksize=1): print(s, st, flush=True)
def draw1(arm, s, B, f, extra):
    r = subprocess.run(["timeout", str(int(1.5 * B) + 60), sys.executable, os.path.abspath(__file__), "one", os.path.abspath(arm), str(s), str(B)], capture_output=True, text=True)
    r = json.loads(r.stdout) if r.returncode == 0 else dict(seed=s, status=f"exit {r.returncode}: {r.stderr[-300:]}", group=next(g for g, (o, _) in reversed(GR.items()) if s % 10000 >= o), right=False, func=False, numeric=False, mse_in=1., mse_ex=1., mae_in=1., mae_ex=1., secs=B, size=0, truth="", key="")
    open(f, "a").write(json.dumps(r | extra) + "\n"); return "ok" if r["status"] == "ok" else "failed"
def report(a, b):
    A, B = ({r["seed"]: r for r in map(json.loads, open(f"{HERE}/results/synth_{n}.jsonl"))} for n in (a, b)); S = sorted(A.keys() & B.keys()); m = lambda R, S, k: float(np.mean([R[s][k] for s in S]))
    print(f"| group | n | right {a} / {b} | gained, lost | numeric | MSE in | MSE ex | MAE in | MAE ex | size | median s |\n|" + "---|" * 11)
    for g in ("classic", "rand", "wide", "nested", "long", "all"):
        T = [s for s in S if g in ("all", A[s]["group"])]
        if T: print(f"| {g} | {len(T)} | {sum(A[s]['right'] for s in T)} / {sum(B[s]['right'] for s in T)} | +{sum(B[s]['right'] > A[s]['right'] for s in T)} -{sum(B[s]['right'] < A[s]['right'] for s in T)} | {sum(A[s]['numeric'] for s in T)} / {sum(B[s]['numeric'] for s in T)} | " + " | ".join(f"{m(A, T, k):.4f} / {m(B, T, k):.4f}" for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {m(A, T, 'size'):.1f} / {m(B, T, 'size'):.1f} | {np.median([A[s]['secs'] for s in T]):.0f} / {np.median([B[s]['secs'] for s in T]):.0f} |")
if __name__ == "__main__":
    if sys.argv[1] == "one": sys.path.insert(0, sys.argv[2]); one(int(sys.argv[3]), float(sys.argv[4]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
