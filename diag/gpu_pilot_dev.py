"""Development sets of the GPU pilot, chosen by rule before any run of it.  Laws 850,000-850,359 (open since 22 December).  A search miss: a331ec8 answered wrongly in the test, and the truth scores > 3 nats above its answer (normal noise).
14 misses: those without sin / cos first (up to 7), the rest with sin / cos; 6 laws answered rightly, 3 + 3; always the lowest seeds.  Wide: the 10 lowest family seeds from 810,000 with p > 500.
usage: BLOCK= GAUDIT= python diag/gpu_pilot_dev.py fit SEED F (one law without sin / cos: a331ec8 with the test's time, then the truth) | choose FITS.jsonl > diag/gpu_pilot_dev.json"""
import sys, json, numpy as np, periodic_diag as D; U, I, S = D.U, D.I, sorted(D.T); np.seterr(all="ignore")
def truth(s): X, y = D.data(s); m = I.Model(X, y, "normal"); m.build(); return max((x.lp for x in D.truth(m, s) if x and m.finite([x])), default=None)
if __name__ == "__main__":
    if sys.argv[1] == "fit":
        s, F = int(sys.argv[2]), float(sys.argv[3]); X, y = D.data(s); d = U.fit1(X, y, "normal", budget=.92 * 60 * F, seed=s, max_gb=8); t = truth(s); print(json.dumps(dict(seed=s, truth=D.T[s]["truth"], lp=d["st0"].lp, lp_truth=t, key=U.key(d["st0"]))), flush=True)
    else:
        P = [json.loads(l) for f in ("early", "late") for l in open(f"results/diag/periodic_{f}.jsonl")]; per = {r["seed"]: (q["best"]["lp"], q["truth"]["lp"]) for r in P for q in [r["runs"]["normal"]] if q["truth"]}; non = {r["seed"]: (r["lp"], r["lp_truth"]) for r in map(json.loads, open(sys.argv[2])) if r["lp_truth"]}
        a, b = (sorted(s for s, (l, t) in q.items() if t > l + 3 and not D.Gr[s]["right"]) for q in (non, per)); print(len(non), "without sin / cos,", len(a), "misses;", len(per), "with,", len(b), "misses", file=sys.stderr); miss = a[:7] + b[:14 - len(a[:7])]; right = [[s for s in S if D.Gr[s]["right"] and D.per(s) == p and D.T[s]["key"]][:3] for p in (False, True)]; assert len(miss) == 14
        sys.path.append(D.os.environ["GAUDIT"] + "/audit"); import family as FA; w = [s for s in range(810_000, 810_100) if FA.draw(s)["X"].shape[1] > 500][:10]
        print(json.dumps(dict(laws=[dict(seed=s, kind=k, truth=D.T[s]["truth"], lp_truth=truth(s)) for k, q in (("miss", miss), ("right", right[0] + right[1])) for s in q], wide=w), indent=1))
