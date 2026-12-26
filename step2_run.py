"""One arm of step 2 on every fifth seed of the open sets.   python step2_run.py ARMS OPEN OUT k/n   (env ARMS: some arms only; OPEN with new_laws in its name: every third nested law)     jobs: (set, arm) in a fixed order; settings as rules_run.py.  Prices: operators' relative prices +1 / -1 bit, then all lengths renormalised (-1 alone is not a code: the symbols already sum to 1)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, subprocess, numpy as np
ARMS = dict(base=("base", {}), start=("start", {}), all=("all", {}), plus1=("base", "+1"), minus1=("base", "-1"), w3=("base", dict(w=.3)), w7=("base", dict(w=.7)), nest1=("base", dict(nest=1.)), nest2=("base", dict(nest=2.)), nest4=("base", dict(nest=4.)), nest12=("base", dict(nest=12.)), hyper=("base", dict(g="hyper"))); NESTED = [*range(850000, 850360, 3)]; SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]
if len(sys.argv) == 5:
    A, OPEN, OUT = sys.argv[1:4]; k, n = map(int, sys.argv[4].split("/")); os.makedirs(OUT, exist_ok=True)
    L = NESTED if "new_laws" in OPEN else SEEDS; W = os.environ.get("ARMS", " ".join(ARMS)).split(); assert set(W) <= set(ARMS)
    for a, s in [(a, s) for s in L for a in W][k::n]:
        if not os.path.exists(f"{OUT}/{a}_{s}.json"): subprocess.run([sys.executable, os.path.abspath(__file__), "one", f"{A}/{ARMS[a][0]}", OPEN, OUT, a, str(s)], check=True)
else:
    _, _, code, OPEN, OUT, a, s = sys.argv; sys.path[0] = code; import model as M, bench_unified as U; assert M.__file__.startswith(code)
    f = [f for f in glob.glob(OPEN + "/*.npz") if f"{s}_X" in np.load(f).files]; assert len(f) == 1 and int(s) in SEEDS + NESTED and not 880000 <= int(s) <= 880359; z = np.load(f[0]); X, y = z[f"{s}_X"], z[f"{s}_y"]; P = ARMS[a][1]
    if isinstance(P, str): Q = {"x": 1, "1": 2, "pointer": 1} | {o: b + int(P) for o, b in M.BITS.items()}; l = np.log2(sum(2. ** -b for b in Q.values())); P = dict(bits={o: float(b + l) for o, b in Q.items()})
    two = bool(y.min() > 0); B = .92 * 120; R = {}
    for noise in ["normal"] + ["lognormal"] * two: R[noise] = U.fit1(X, y, noise, budget=(B / 2 if noise == "normal" else B - R["normal"]["secs"]) if two else B, seed=0, max_gb=3, prior=P)
    w = max(R, key=lambda n: R[n]["logZ"]); st = R[w]["st"]; big = [float(np.abs(c).max()) for c in M.Model(X, y).design(st.trees, st.v[1 + len(st.trees):]).T[1:]]
    json.dump(dict(seed=int(s), arm=a, noise=w, top=st.top, trees=repr(st.trees), v=st.v.tolist(), lp=st.lp, big=big, secs=sum(r["secs"] for r in R.values())), open(f"{OUT}/{a}_{s}.tmp", "w")); os.rename(f"{OUT}/{a}_{s}.tmp", f"{OUT}/{a}_{s}.json"); print(a, s, round(sum(r["secs"] for r in R.values())), flush=True)
