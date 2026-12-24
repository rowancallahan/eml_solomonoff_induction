"""Development laws of the GPU pilot, chosen by rule from the open laws 850,000-850,359, before any run of the pilot on them.  CODE = the new default version (a331ec8 + main_next.patch).
Candidates: the laws a331ec8 answered wrongly in the test of 22 December, and the 12 lowest it answered rightly (6 without, 6 with sin / cos).  Each gets one fit of the new version (normal noise, .92 x 120 F s) and the score of the truth in the same model.
Search miss = the truth is proven finite and scores > 3 nats above the answer.  Taken: 14 misses, those without sin / cos first (up to 7), always the lowest seeds; if there are fewer than 14, all of them; and 6 laws where the answer scores at least the truth - 1 nat (3 + 3, lowest seeds of the 12).
usage: CODE= BLOCK= GAUDIT= python diag/gpu_pilot_dev.py list | fit SEED F | choose FITS.jsonl"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.environ["CODE"]); import model, infer, bench_unified as U; assert all(m.__file__.startswith(os.environ["CODE"] + "/") for m in (model, infer, U))
import json, numpy as np; sys.path.append(os.path.dirname(os.path.abspath(__file__))); import periodic_diag as D; assert D.I is infer and D.M is model; np.seterr(all="ignore"); S = sorted(D.T); ok = lambda s: D.Gr[s]["right"]
right = [s for p in (False, True) for s in [s for s in S if ok(s) and D.per(s) == p][:6]]; cand = [s for s in S if not ok(s)] + right
if sys.argv[1] == "list": print(*cand, sep="\n")
if sys.argv[1] == "fit":
    s, F = int(sys.argv[2]), float(sys.argv[3]); X, y = D.data(s); d = U.fit1(X, y, "normal", budget=.92 * 120 * F, seed=s, max_gb=8); m = infer.Model(X, y, "normal"); m.build(); t = max((x.lp for x in D.truth(m, s) if x and m.finite([x])), default=None)
    print(json.dumps(dict(seed=s, lp=float(d["st0"].lp), lp_truth=None if t is None else float(t), secs=d["secs"] / F, key=U.key(d["st0"]))), flush=True)
if sys.argv[1] == "choose":
    R = {r["seed"]: r for r in map(json.loads, open(sys.argv[2]))}; assert set(R) == set(cand); T = [s for s in cand if R[s]["lp_truth"] is not None]; miss = [s for s in T if R[s]["lp_truth"] > R[s]["lp"] + 3 and not ok(s)]; a, b = ([s for s in miss if D.per(s) == p] for p in (False, True)); a, b = a[:7], b[:14 - len(a[:7])]
    g = [s for p in (False, True) for s in [s for s in right if D.per(s) == p and s in T and R[s]["lp"] >= R[s]["lp_truth"] - 1][:3]]; print(len(cand) - 12, "laws a331ec8 missed;", len(miss), "search misses of the new version,", sum(not D.per(s) for s in miss), "of them without sin / cos", file=sys.stderr); assert len(g) == 6
    print(json.dumps(dict(laws=[dict(seed=s, kind=k, truth=D.T[s]["truth"], lp_truth=R[s]["lp_truth"]) for k, q in (("miss", a + b), ("right", g)) for s in q]), indent=1))
