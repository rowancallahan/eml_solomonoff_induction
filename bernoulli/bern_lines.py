"""The two extra lines of the output for bernoulli: "many small effects" and the near-tie note.   usage: python bern_lines.py run DIR OUT.jsonl | report OUT.jsonl   (DIR: 9db21775 + next.patch)
Sets 0-59 of bern_sim.py (a short law) and 100-119: every one of 20 or 40 inputs has a small effect, 500 or 1,000 rows, standard deviation of the logit 1.5"""
import os, sys, json, time; import bern_sim as S; import numpy as np; from multiprocessing import get_context
def job(a):
    k, d = a; np.seterr(all="ignore"); sys.path.insert(0, d); os.chdir(d); import model as M, bench_unified as U
    if k < 100: kind, X, y, Z, z, e, ez, T = S.draw(k, M)
    else: r = np.random.default_rng([20261227, k]); N, p = int(r.choice([500, 1000])), int(r.choice([20, 40])); W = r.standard_normal((N + 4000, p)); e = W @ r.standard_normal(p); e *= 1.5 / e.std(); u = (r.random(len(W)) < 1 / (1 + np.exp(-e))) * 1.; kind, X, y, Z, z, T = "small effects", W[:N], u[:N], W[N:], u[N:], ()
    t = time.time(); r = U.fit(X, y, "bernoulli", budget=60.)[1]; s, lead = r["dense"]; st = r["st"]; miss = [M.show(c) for c in T if c not in st.trees]; o = 1 / (1 + np.exp(-U.pred(s, Z))); print(k, kind, round(time.time() - t), flush=True)
    return dict(set=k, kind=kind, N=len(y), p=X.shape[1], terms=[M.show(c) for c in st.trees], miss=miss, lead=float(lead), lev=float(s.lev), near=r["near"], near_secs=r["near_secs"], secs=time.time() - t, say=r["say"], log_eq=S.loss(U.prob(st, Z), z)["log"], log_line=S.loss(o, z)["log"])
def report(f):
    R = [json.loads(l) for l in open(f)]; A, B = [r for r in R if r["set"] < 60], [r for r in R if r["set"] >= 100]; assert (len(A), len(B)) == (60, 20); x, y = sum(r["lead"] > 0 for r in A), sum(r["lead"] > 0 for r in B); m = lambda R, k: np.mean([r[k] for r in R]); W = [r for r in A if r["miss"]]; note = lambda r: any("Not settled" in q for q in r["near"]); named = [r["set"] for r in W if any(f" {t}" in " ".join(r["near"]) for t in r["miss"])]
    print(f"MARK 5a small effects lead on at most 3 of 60 sets with a short law: {'met' if x <= 3 else 'FAILED'} {x}\nMARK 5b they lead on at least 14 of 20 sets with many small effects: {'met' if y >= 14 else 'FAILED'} {y}\nlog loss, equation / line: short laws {m(A, 'log_eq'):.4f} / {m(A, 'log_line'):.4f}, small effects {m(B, 'log_eq'):.4f} / {m(B, 'log_line'):.4f}")
    print(f"near-tie note (no mark): appears on {sum(map(note, A))} of 60; of the {len(W)} sets with a wrong or missing term it names the true one in {len(named)}: {named}; on the {60 - len(W)} right ones it appears on {sum(note(r) for r in A if not r['miss'])} | not finished: {sum('Not checked' in ' '.join(r['near']) for r in R)}, slowest {max(r['near_secs'] for r in R):.1f} s | slowest fit {max(r['secs'] for r in R):.0f} s\nexample:\n" + next(r["say"] for r in W if note(r)))
if __name__ == "__main__":
    if sys.argv[1] == "report": report(sys.argv[2]); sys.exit()
    d, f = map(os.path.abspath, sys.argv[2:4]); done = {json.loads(l)["set"] for l in open(f)} if os.path.exists(f) else set()
    with get_context("spawn").Pool(4, maxtasksperchild=1) as P, open(f, "a") as o:
        for r in P.imap_unordered(job, [(k, d) for k in [*range(60), *range(100, 120)] if k not in done], chunksize=1): o.write(json.dumps(r) + "\n"); o.flush()
