"""Arm 4 with restarts: a331ec8 from seeds 0, 1, 2, ... until 600 s are used (no new start with under 30 s left), the best score counts.  Prints no score.   usage: GAUDIT= python diag/gpu_pilot_arm4b.py SEED OUT.jsonl"""
import sys, json, time; import gpu_pilot as G; I, U = G.I, G.U; s, out = int(sys.argv[1]), sys.argv[2]; assert s in {l["seed"] for l in json.load(open(G.DEV))["laws"]}; G.torch.set_num_threads(1)
X, y = G.law(s); t = time.time(); L = []; n = 0
while (left := t + 600 - time.time()) > 30: d = U.fit1(X, y, "normal", budget=.92 * left, seed=len(L), max_gb=8); L.append(d["st0"]); n += d["n_scored"]
secs = time.time() - t; st = max(L, key=lambda x: x.lp); m = I.Model(X, y, "normal"); assert m.finite([st]) and secs < 630
open(out, "a").write(json.dumps(dict(kind="law", seed=s, arm=4, secs=round(secs, 1), lp=float(st.lp), key=U.key(st), trees=n, per_sec=round(n / secs), gb=None, device="cpu", restarts=len(L), lps=[float(x.lp) for x in L])) + "\n"); print(s, "done", round(secs), "s,", len(L), "starts")
