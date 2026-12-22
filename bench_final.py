"""Frozen test, three arms. RESULT: B and C tested, NOT ADOPTED (notes/synthesis.md, part 3). (B and C: prior changes.) Groups, seeds and marks fixed before the first run; report below.
  A  the merged version      B  A + every input at once as one extra state (Model.dense)      C  B + a size prior for the linear part of every equation (Model.pk): a size, then uniformly which inputs; non-linear roots pay their code
  (C was changed before any run of this test: its first version, aad1952, priced only purely linear equations by size and lost 4 of 31 non-linear roots beside linear terms on 36 development sets)
  few    761,000+ (48)  linear, 1-5 terms              many  762,000+ (40)  linear, 10-40 terms            dense 763,000+ (32)  linear, every input counts
         p in (20, 100, 500, 1000) (dense: 20-200), N in (50, 100, 200), inputs independent or AR(.7), SNR = var f / var noise in (1, 3, 10)
  near   764,000+ (48)  nearly linear laws: one smooth function of 1-2 of p = 1-5 inputs on a narrow range U(1, 1 + w), w in (.3, .6, 1), N in (100, 300, 1000), SNR in (100, 400, 2500)
  classic 765,000+ (60) and rand 766,000+ (40): bench_rand.rand_classic, sim_rand        wide 767,000+ (40): bench_synth.wide (products, single functions, laws among 100-1000 inputs; linear kind too)
  mixed 768,000+ (36)  2, 5 or 10 linear terms + one non-linear term (a function of one other input or a product of two), p in (15, 50, 200), N in (100, 300), SNR in (5, 20), inputs U(.5, 3); its weight as large as a linear term's
MARKS for B and for C, each against A (all must hold; squared error relative to the training median, capped at 1, no answer = 1; mean over the group)
  1 many + dense: squared error in range at least 10% lower          2 few: squared error at most 2% higher, right not down by more than 1
  3 near: squared error in range and beyond at most 2% higher, right not down by more than 1
  4 classic: squared error at most 2% higher, right not down by more than 1        5 rand + wide: squared error at most 2% higher, right not down by more than 2
  6 mixed: squared error at most 2% higher, right not down by more than 1 (added after the review of C, which prices k linear terms lower alone than beside a non-linear root)
First start (15:06 UTC, shard 7 of 8, one host) stopped after a minute: arm C crashed in an assertion on 2 draws of the group few; only status and error text were read, its rows were discarded, scores are unchanged by the fix.
Count data (noise poisson): the script of 0d65c30 stopped before the fit (a missing dictionary key); exactly these draws are run again with this version, their later rows count.
Reported, no mark: p > N, absolute error, extrapolation, size, time, share of dense answers, wins and losses, 90% intervals.
Right: linear groups: the roots are exactly the true inputs; the others: refit to the noiseless target within 1e-6 (bench_unified.check) and not the all-inputs answer.
A and B: one run (B only adds a state to the scored ones, key "dense" in the cache), so nothing else differs; C: a second run, back to back on the same host. Rows hold the whole structure and all constants at full precision.
usage: python bench_final.py run B_DIR C_DIR k/n [HOST_FACTOR]  (4 processes, resumes, prints status only; push results/final_k.jsonl as "unread") | report"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np, bench_synth as S
from multiprocessing.pool import ThreadPool
HERE = os.path.dirname(os.path.abspath(__file__)); SIZE = dict(few=48, many=40, dense=32, near=48, classic=60, rand=40, wide=40, mixed=36); OFF = {g: 761000 + 1000 * i for i, g in enumerate(SIZE)}
NEAR = dict(ln=lambda a, b: np.log(a), sqrt=lambda a, b: np.sqrt(a), inv=lambda a, b: 1 / a, exp=lambda a, b: np.exp(-a), sat=lambda a, b: a / (.5 + a), prod=lambda a, b: a * b, ratio=lambda a, b: a / b, norm=lambda a, b: np.sqrt(a * a + b * b))
def linear(g, seed):
    rng = np.random.default_rng([seed, 9]); p, N, snr, ar = int(rng.choice((20, 50, 100, 200) if g == "dense" else (100, 500, 1000) if g == "many" else (20, 100, 500, 1000))), int(rng.choice((50, 100, 200))), float(rng.choice((1, 3, 10))), float(rng.choice((0, .7)))
    k = p if g == "dense" else int(rng.integers(1, 6)) if g == "few" else int(rng.integers(10, 41)); J = np.sort(rng.permutation(p)[:k]); c = rng.choice([-1, 1], k) * rng.uniform(.5, 1.5, k)
    def U(n, e):
        Z = rng.standard_normal((n, p))
        for j in range(1, p): Z[:, j] = ar * Z[:, j - 1] + np.sqrt(1 - ar * ar) * Z[:, j]
        return Z * (1.5 if e else 1)
    return S.finish(rng, lambda X: 1 + X[:, J] @ c, U(N, 0), U(1000, 0), U(1000, 1), snr ** .5, dict(inputs=J.tolist(), b=c.tolist()), dict(group=g, kind=g, seed=seed, terms=k, ar=ar))
def near(seed):
    rng = np.random.default_rng([seed, 10]); u = list(NEAR)[seed % 8]; two = u in ("prod", "ratio", "norm"); p, N, snr, w = int(rng.integers(1 + two, 6)), int(rng.choice((100, 300, 1000))), float(rng.choice((100, 400, 2500))), float(rng.choice((.3, .6, 1))); i, j = (*rng.permutation(p), 0)[:2]; c = rng.uniform(1, 3) * rng.choice([-1, 1])
    U = lambda lo, hi, n: rng.uniform(lo, hi, (n, p)); return S.finish(rng, lambda X: 1 + c * NEAR[u](X[:, i], X[:, j]), U(1, 1 + w, N), U(1, 1 + w, 1000), U(1 + w, 1 + 1.4 * w, 1000), snr ** .5, f"1 + {c}*{u}(x{i + 1}, x{j + 1})", dict(group="near", kind=u, seed=seed, w=w))
def mixed(seed):
    rng = np.random.default_rng([seed, 11]); k, u = (2, 5, 10)[seed % 3], ("ln", "inv", "sat", "exp", "prod", "prod")[seed // 3 % 6]; p, N, snr = int(rng.choice((15, 50, 200))), int(rng.choice((100, 300))), float(rng.choice((5, 20))); J = rng.permutation(p); i, j = J[k:k + 2]; c = rng.choice([-1, 1], k) * rng.uniform(.5, 1.5, k); P = rng.uniform(.5, 3, (4000, p)); h = lambda X: NEAR[u](X[:, i], X[:, j]); b = float(rng.choice([-1, 1]) * P[:, 0].std() / h(P).std())
    U = lambda lo, hi, n: rng.uniform(lo, hi, (n, p)); return S.finish(rng, lambda X: 1 + X[:, J[:k]] @ c + b * h(X), U(.5, 3, N), U(.5, 3, 1000), U(3, 4, 1000), snr ** .5, f"1 + {c.tolist()} x{(J[:k] + 1).tolist()} + {b}*{u}(x{i + 1}, x{j + 1})", dict(group="mixed", kind=u, seed=seed, terms=k))
def data(seed):
    g = next(g for g in reversed(OFF) if seed >= OFF[g]); assert 0 <= seed - OFF[g] < SIZE[g]
    if g in ("few", "many", "dense"): return linear(g, seed)
    if g in ("near", "mixed"): return globals()[g](seed)
    if g == "wide": return S.wide(seed)
    import bench_rand as BR; D = (BR.rand_classic if g == "classic" else BR.sim_rand)(seed); D["noise"] = BR.FIT[D["meta"]["noise_family"]]; D["lim"] = (lambda top: BR.nroots(D["terms"], top)) if D["meta"]["fam"] != "law" else None; D["meta"] |= dict(group=g, kind=D["meta"]["fam"], seed=seed); return D
def one(seed, B):
    import graph_eml as G, bench_unified as U; assert G.__file__.startswith(sys.path[0]), G.__file__; D = data(seed); X, y, two = D["X"], D["y"], D["y"].min() > 0 and D["noise"] != "poisson"; med, t0, R = np.median(y), time.time(), {}
    for n in [D["noise"]] + ["lognormal" if D["noise"] == "normal" else "normal"] * bool(two): R[n] = U.fit1(X, y, n, seed=seed, max_gb=3, budget=B / 2 if two and not R else B - (time.time() - t0))  # as bench_unified.fit
    secs = time.time() - t0
    assert "normal" not in R or "dense" in R["normal"]["m"].cache, "the all-inputs state is missing"
    for ans in ["full"] + ["nodense"] * any("dense" in r["m"].cache for r in R.values()):
        C = {n: r["m"].finite([x for k, x in r["m"].cache.items() if ans == "full" or k != "dense"]) for n, r in R.items()}; n = max(C, key=lambda n: np.logaddexp.reduce([x.lp for x in C[n]])); b = max(C[n], key=lambda x: x.lp); all_in = b is R[n]["m"].cache.get("dense"); st = b if all_in else R[n]["m"].polish(b); st = st if R[n]["m"].finite([st]) else b; out = {}  # selection as in bench_unified.fit1
        for z, Z, f in (("in", D["Xt"], D["ft"]), ("ex", D["Xe"], D["fe"])):
            pr = U.pred(st, Z); k = np.isfinite(f); bad = not np.isfinite(pr[k]).all(); m = np.abs(pr[k] - f[k]), np.abs(med - f[k]); out |= {"mse_" + z: 1. if bad else min(1., float((m[0] ** 2).mean() / (m[1] ** 2).mean())), "mae_" + z: 1. if bad else min(1., float(m[0].mean() / m[1].mean()))}
        g = D["meta"]["group"]; tr = D["truth"]["inputs"] if g in SIZE and isinstance(D["truth"], dict) else None
        right = not st.top and sorted(st.trees) == sorted(("x", j) for j in tr) if tr is not None else not all_in and bool(U.check(R[n] | dict(st=st), D["Xt"], D["ft"], 1e-6)[0] and (D["lim"] is None or len(st.trees) <= D["lim"](st.top)))
        print(json.dumps(D["meta"] | out | dict(ans=ans, truth=D["truth"], top=int(st.top), trees=repr(st.trees), v=[float(x) for x in st.v], noise=D["noise"], rule_noise=n, right=bool(right), all_inputs=bool(all_in), lp=float(st.lp), size=sum(len(G.nodes(e)) for e in st.trees) + len(st.trees) + int(st.top), secs=secs, status="ok"), default=lambda o: o.item()))
def draw1(d, s, B, f, extra):
    r = subprocess.run(["timeout", str(int(1.5 * B) + 60), sys.executable, os.path.abspath(__file__), "one", d, str(s), str(B)], capture_output=True, text=True); L = [json.loads(l) for l in r.stdout.splitlines()] if r.returncode == 0 else [dict(seed=s, ans="full", group=next(g for g in reversed(OFF) if s >= OFF[g]), status=f"exit {r.returncode}: {r.stderr[-2000:]}", right=False, all_inputs=False, mse_in=1., mse_ex=1., mae_in=1., mae_ex=1., secs=B, size=0)]
    open(f, "a").write("".join(json.dumps(l | extra) + "\n" for l in L)); return L[0]["status"][:7]
def run(b, c, part, F=None):
    D = dict(B=os.path.abspath(b), C=os.path.abspath(c)); k, n = map(int, part.split("/")); f = f"{HERE}/results/final_{k}.jsonl"; code = {a: subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"], text=True).strip() for a, d in D.items()}; assert [("def dense(" in t, "def pk(" in t) for d in D.values() for t in [open(d + "/model.py").read()]] == [(True, False), (True, True)]
    assert not any(subprocess.check_output(["git", "-C", d, "status", "--porcelain", "-uno"], text=True) for d in D.values()); J = [OFF[g] + i for g in SIZE for i in range(SIZE[g])][k::n]; done = {(r["seed"], r["arm"]) for r in map(json.loads, open(f)) if "KeyError: 'poisson'" not in r["status"]} if os.path.exists(f) else set()
    W, git = "/tmp/ref_7f6ec0d", lambda *a: subprocess.check_output(["git", "-C", HERE, *a], text=True)  # reference seconds: `rand_like.py fair_term 109` = 20.3 s with the code of 7f6ec0d (the later scripts it needs come from 39e780c)
    if not os.path.exists(W): git("worktree", "add", "--detach", W, "7f6ec0d"); [open(f"{W}/{x}", "w").write(git("show", f"39e780c:{x}")) for x in git("ls-tree", "--name-only", "39e780c").split() if x.endswith(".py") and not os.path.exists(f"{W}/{x}")]
    assert subprocess.check_output(["git", "-C", W, "rev-parse", "HEAD"], text=True).startswith("7f6ec0d")
    ref = lambda _: (time.time(), subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=W, check=True, capture_output=True), time.time())
    with ThreadPool(4) as P:
        F = float(F or np.median([b - a for a, _, b in P.map(ref, range(4), chunksize=1)]) / 20.3); B = .92 * 120 * F; print("host factor", round(F, 3), len(J), "draws", flush=True)
        go = lambda s: (s, [draw1(d, s, B, f, dict(arm=a, F=F, code=code[a])) for a, d in list(D.items())[::1 if s // n % 2 else -1] if (s, a) not in done])
        for s in P.imap_unordered(go, J, chunksize=1): print(*s, flush=True)
def report():
    import glob; R = [json.loads(l) for f in sorted(glob.glob(f"{HERE}/results/final_[0-9].jsonl")) for l in open(f)]; T = [OFF[g] + i for g in SIZE for i in range(SIZE[g])]; X = {a: {r["seed"]: r for r in R if r["arm"] == a and r["ans"] == "full"} for a in "BC"}; X["A"] = X["B"] | {r["seed"]: r for r in R if r["arm"] == "B" and r["ans"] == "nodense"}
    assert all(sorted(x) == T for x in X.values()), {a: len(x) for a, x in X.items()}; assert all(X["B"][s]["F"] == X["C"][s]["F"] for s in T); print("failed", {a: sum(x[s]["status"] != "ok" for s in T) for a, x in sorted(X.items())}); [compare(a, b, X[a], X[b], T) for a, b in ("AB", "AC", "BC")]
def compare(a, b, A, B, T):
    v = lambda X, U, k: np.array([X[s][k] for s in U], float); G = {g: [OFF[g] + i for i in range(SIZE[g])] for g in SIZE}; size = {s: data(s)["X"].shape for s in G["few"] + G["many"] + G["dense"]}; G |= {f"mixed, {k} linear terms": [s for s in G["mixed"] if (2, 5, 10)[s % 3] == k] for k in (2, 5, 10)}; G |= {"many + dense": G["many"] + G["dense"], "rand + wide": G["rand"] + G["wide"], "linear, p > N": [s for s, (N, p) in size.items() if p > N], "all": T}; rng = np.random.default_rng(0)
    print(f"\n{a} -> {b}\n| group | n | right | +, - | MSE in | change, 90% interval | MSE ex | MAE in | MAE ex | size | all-inputs answers | median s |\n|" + "---|" * 12)
    for g, U in G.items():
        d = lambda k, f=".4f": f"{v(A, U, k).mean():{f}} -> {v(B, U, k).mean():{f}}"; x, y, r = v(A, U, "mse_in"), v(B, U, "mse_in"), v(B, U, "right") - v(A, U, "right"); i = rng.integers(0, len(U), (10000, len(U))); q = y[i].mean(1) / x[i].mean(1) - 1; sec = lambda X: np.median([X[s]["secs"] / X[s]["F"] for s in U])
        print(f"| {g} | {len(U)} | {v(A, U, 'right').sum():.0f} -> {v(B, U, 'right').sum():.0f} | +{(r > 0).sum()} -{(r < 0).sum()} | {d('mse_in')} | {y.mean() / x.mean() - 1:+.1%} [{np.quantile(q, .05):+.1%}, {np.quantile(q, .95):+.1%}] | {d('mse_ex')} | {d('mae_in')} | {d('mae_ex')} | {d('size', '.1f')} | {v(B, U, 'all_inputs').sum():.0f} | {sec(A):.0f} -> {sec(B):.0f} |")
    q = lambda g, k="mse_in": v(B, G[g], k).mean() / v(A, G[g], k).mean(); d = lambda g: v(B, G[g], "right").sum() - v(A, G[g], "right").sum()
    M = {"1 many + dense": q("many + dense") <= .9, "2 few": q("few") <= 1.02 and d("few") >= -1, "3 near": q("near") <= 1.02 and q("near", "mse_ex") <= 1.02 and d("near") >= -1, "4 classic": q("classic") <= 1.02 and d("classic") >= -1, "5 rand + wide": q("rand + wide") <= 1.02 and d("rand + wide") >= -2, "6 mixed": q("mixed") <= 1.02 and d("mixed") >= -1}
    if a == "A": print("MARKS", b, {k: bool(x) for k, x in M.items()}, "PASSED" if all(M.values()) else "FAILED")
if __name__ == "__main__":
    if sys.argv[1] == "one": sys.path.insert(0, sys.argv[2]); one(int(sys.argv[3]), float(sys.argv[4]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
