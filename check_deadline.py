"""Runs that hit the deadline: every scored state must carry its own prior, the answer must have the lp of a refit from its constants plus its prior.  usage: python check_deadline.py [SEED:SECONDS ...]   (one JSON row each)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np, bench_synth as S, infer as I, bench_unified as U
for a in sys.argv[1:]:
    seed, B = a.split(":"); D = S.data(int(seed)); t = time.time(); m, _ = I.fast(D["X"], D["y"], D["noise"], budget=float(B)); secs = time.time() - t
    bad = [x for k, x in m.cache.items() if abs(x.lpr - m.lprior(*k)) > 1e-9]; b = max(m.finite(), key=lambda s: s.lp); b0 = max(m.finite(), key=lambda s: s.lev + m.lprior(s.top, s.trees))
    l = m.fit(b.top, b.trees, b.v[1 + len(b.trees):])[0]; print(json.dumps(dict(seed=int(seed), budget=float(B), secs=round(secs, 2), late=secs > float(B), n_scored=len(m.cache), wrong_prior=len(bad), worst=round(max([x.lpr - m.lprior(x.top, x.trees) for x in bad], default=0.), 1),
        answer=U.key(b)[:150], lp=round(float(b.lp), 3), lp_refit=round(float(l + m.lprior(b.top, b.trees)), 3), answer_changed=b is not b0)), flush=True)
