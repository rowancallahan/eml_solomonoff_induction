"""For the rows of p1000.py: score the true structure (free constants) under the same model and compare with the answer. No search.
usage: python p1000_truth.py CODE_DIR ROWS.jsonl -> one JSON row per data set: verdict "search" (truth scores higher) | "prior" (answer scores higher: not learnable with this prior at this N and noise)."""
import os, sys, re, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path[:0] = [sys.argv[1], os.path.dirname(os.path.abspath(__file__))]; import numpy as np, graph_eml as G, p1000 as P
x = lambda j: ("x", j - 1); c = lambda e: ("sc", e)
TR = [[[("mul", x(12), x(20)), x(4), x(8)]], [[("div", x(12), x(20)), x(4), x(8), x(30)]], [[("exp", c(x(12))), x(4), x(8)]], [[("sqrt", x(12)), x(4), x(8)]], [[("sin", c(x(12))), x(4), x(8)]], [[("mul", ("mul", x(12), x(20)), x(33)), x(4), x(8)]],
      [[("div", x(12), ("sh", x(20), "1")), x(4)], [("div", x(12), ("sh", x(20))), x(4)]], [[("exp", ("neg", x(12))), x(4), x(8), x(30)], [("exp", c(x(12))), x(4), x(8), x(30)]], [[("sq", x(12)), x(4), x(8)]], [[("mul", x(12), ("sin", c(x(20)))), x(4), x(8)]]]
for r in sorted(map(json.loads, open(sys.argv[2])), key=lambda r: (r["k"], r["n"])):
    X, y, *_ = P.data(r["k"], r["n"]); m = G.Model(X, y); t = max((m.state(0, [(e, None) for e in tr]) for tr in TR[r["k"]]), key=lambda s: s.lp); true = set(re.findall(r"x\d+", r["truth"])); got = set(re.findall(r"x\d+", r["key"]))
    assert np.isfinite(t.lp), r["truth"]; d = t.lp - r["lp"]
    print(json.dumps(dict(truth=r["truth"], n=r["n"], exact=r["exact"], lp_truth=round(float(t.lp), 2), lp_answer=r["lp"], nats=round(float(d), 2), verdict="found" if r["exact"] else "search" if d > 0 else "prior", true_inputs=len(true), found=len(true & got), false=len(got - true), answer=r["key"][:80])), flush=True)
