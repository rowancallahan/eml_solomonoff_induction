"""peel alone on development draws of bench_synth (>= 750,000): SHARD=k/n python wide_dev.py OFFSET N"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, time, numpy as np, bench_synth as S, graph_eml as G
from bench_unified import key, shard, check
for s in shard(range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2]))):
    D = S.data(s); m = G.Model(D["X"], D["y"]); t = time.time(); m.build(vs=(), level=-1); st, tab = G.peel(m, m.state(0, [])); t = time.time() - t; ok = check(dict(st=st, m=m), D["Xt"], D["ft"], 1e-6)[0]
    print("YES" if ok else "no ", s, "N%d p%d snr%d" % tuple(D["meta"][k] for k in ("N", "p", "snr")), f"{t:.1f}s n{len(tab)} lp {st.lp:.1f} | {D['truth'][:95]} | {key(st)[:110]}", flush=True)
