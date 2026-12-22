"""Rerun, with the deadline bug fixed, the runs it can have touched: either arm reached 97% of its budget, or (y > 0, two noise models, the first gets half the budget) 97% of half of it. Both arms, same budget.
usage: python redo_deadline.py OLD FIX A.jsonl B.jsonl OUT_A OUT_B HOST_FACTOR [list]     OLD, FIX: code of the two arms WITH the bug fix; A, B: rows of the arms without it; OUT_*: names for results/synth_OUT.jsonl"""
import sys, json, os, bench_synth as S
from multiprocessing.pool import ThreadPool
old, fix, a, b, oa, ob, F = sys.argv[1:8]; F = float(F); L = lambda f, arm: {r["seed"]: r for r in map(json.loads, open(f)) if r.get("arm", arm) == arm}; A, B = L(a, "base"), L(b, "new"); assert A.keys() == B.keys()
for d in (old, fix): assert "s.lprior(top, trees), None)  # (the prior is kept" in open(d + "/infer.py").read() or "def adopt" not in open(d + "/infer.py").read(), d
def hit(s):
    D = S.data(s); two = D["y"].min() > 0 and D["noise"] != "poisson"; return any(r["secs"] >= .97 * .92 * 120 * r.get("F", F) / (1 + two) for r in ([A[s]] if "def adopt" in open(old + "/infer.py").read() else []) + [B[s]])  # code without adopt cannot have the bug
J = [s for s in sorted(A) if hit(s)]; print(len(J), "of", len(A), "draws", J, flush=True); f = {n: f"{S.HERE}/results/synth_{n}.jsonl" for n in (oa, ob)}; done = {n: {json.loads(l)["seed"] for l in open(p)} if os.path.exists(p) else set() for n, p in f.items()}
if len(sys.argv) < 9:
    with ThreadPool(4) as P: [print(*x, flush=True) for x in P.imap_unordered(lambda s: (s, [S.draw1(d, s, .92 * 120 * F, f[n], {}) for d, n in ((old, oa), (fix, ob)) if s not in done[n]]), J, chunksize=1)]
