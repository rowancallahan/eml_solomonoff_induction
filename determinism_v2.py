"""Determinism check: run one classic row with v2 (V2DIR) in this process; print lp and key. usage: python determinism_v2.py TARGET_PREFIX LVL SEED"""
import os, sys
sys.path.insert(0, os.environ.get("V2DIR", "/tmp/v2"))
import json, bench_unified as B, bench_classic as BC
t = next(k for k in BC.T if k.startswith(sys.argv[1])); X, y, Xg, fg = BC.data(t, float(sys.argv[2]), int(sys.argv[3])); g = B.fit1(X, y, "normal", seed=int(sys.argv[3]))
print(json.dumps(dict(t=t[:12], lvl=sys.argv[2], seed=sys.argv[3], lp=round(float(g["st"].lp), 3), key=B.key(g["st"]))))
