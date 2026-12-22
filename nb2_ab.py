"""Last round, DEVELOPMENT data: plain Poisson (f258d6a + deadline fix) against the two count families (+ notes/patches/negbin_family.patch; noise "negbin" = search both, keep higher logZ).
usage: WT=dir python nb2_ab.py list | run | report.  WT/nb2 = the patched tree.  Everything else (budget, scoring, pairing) as nb_ab.py.  Rows: results/nb2_ab.jsonl.
Cases, stated before any fit (results/nb2_seeds.json): the first 40 true-Poisson and the first 40 negative binomial (nb2, nb10) sim_rand seeds from 3400 that nb_ab.py has not fitted -> the verdict;
the 48 runs of bench_poisson (seen before) -> reported only.
MARKS, fixed before any paired fit: on the 40 true-Poisson draws right down by at most 1 AND err (MSE, in and ex averaged, capped) up at most 3%;  on the 40 negative binomial draws err at least 20% lower."""
import sys, os, json, itertools, numpy as np
import nb_ab as A
SEEDS, A.OUT = f"{A.ROOT}/results/nb2_seeds.json", f"{A.ROOT}/results/nb2_ab.jsonl"; A.ARMS["negbin"], A.SCRIPT = f"{A.W}/nb2", os.path.abspath(__file__)

def seeds():
    sys.path.append(A.ARMS["base"]); import bench_rand as BR; q = dict(poisson=[], nb=[])
    seen = {int(json.loads(l)["case"].split("|")[1]) for l in open(f"{A.ROOT}/results/nb_ab.jsonl") if l.startswith('{"family') and '"draw|' in l}
    assert len(seen) == 40, len(seen)
    for s in itertools.count(3400):
        if s in seen: continue  # fitted in the first negbin test (nb_ab.py, seeds from 3300): not fresh
        f = BR.sim_rand(s)["meta"]["noise_family"]; k = "poisson" if f == "poisson" else "nb" if f in ("nb2", "nb10") else None
        if k and len(q[k]) < 40: q[k].append(s)
        if min(map(len, q.values())) == 40: return q

def cases(): q = json.load(open(SEEDS)); return [f"draw|{s}" for s in sorted(q["poisson"] + q["nb"])] + [c for c in A.cases_nb() if c.startswith("suite")]

def run():
    J = cases(); assert len(J) == 128; done = {(r["case"], r["arm"]) for r in map(json.loads, open(A.OUT))} if os.path.exists(A.OUT) else set()
    with A.ThreadPool(4) as P:
        F = A.V.cal(P); print("host factor", round(F, 3), flush=True)
        for c, st in P.imap_unordered(lambda x: (x[1], [A.go(a, x[1], F) for a in (list(A.ARMS) if x[0] % 2 else list(A.ARMS)[::-1]) if (x[1], a) not in done]), enumerate(J), chunksize=1): print(c, st, flush=True)
    print("ALL DONE", flush=True)

def report():
    R = [json.loads(l) for l in open(A.OUT)]; B, N = ({r["case"]: r for r in R if r["arm"] == a} for a in A.ARMS); q = json.load(open(SEEDS)); assert len(R) == 256 and len(B) == len(N) == 128
    m = lambda X, T, k: float(np.mean([X[c][k] for c in T])); err = lambda X, T: (m(X, T, "mse_in") + m(X, T, "mse_ex")) / 2
    G = {"fresh true Poisson": [f"draw|{s}" for s in q["poisson"]], "fresh negative binomial": [f"draw|{s}" for s in q["nb"]], "suite (seen)": [c for c in B if c[:5] == "suite"]}
    print("| cases | n | right Poisson / two families | gained, lost | err | MSE in | MSE ex | MAE in | MAE ex | mean s | median s | negbin chosen |\n|" + "---|" * 12)
    for n, T in G.items():
        print(f"| {n} | {len(T)} | {sum(B[c]['right'] for c in T)} / {sum(N[c]['right'] for c in T)} | +{sum(N[c]['right'] > B[c]['right'] for c in T)} -{sum(B[c]['right'] > N[c]['right'] for c in T)} | {err(B, T):.4f} / {err(N, T):.4f} | " +
              " | ".join(f"{m(B, T, k):.4f} / {m(N, T, k):.4f}" for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {m(B, T, 'secs'):.1f} / {m(N, T, 'secs'):.1f} | {np.median([B[c]['secs'] for c in T]):.1f} / {np.median([N[c]['secs'] for c in T]):.1f} | {sum(N[c].get('rule') == 'negbin' for c in T)} |")
    p, nb = G["fresh true Poisson"], G["fresh negative binomial"]; d = sum(N[c]["right"] for c in p) - sum(B[c]["right"] for c in p); ep = err(N, p) / err(B, p) - 1; en = err(N, nb) / err(B, nb) - 1
    ok = d >= -1 and ep <= .03 and en <= -.2
    print(f"\ntrue Poisson: right {d:+d} (at most -1), err {100 * ep:+.1f}% (at most +3%) | negative binomial: err {100 * en:+.1f}% (at least -20%) -> {'PASS' if ok else 'FAIL'}")
    print("no answer:", [(r["case"], r["arm"], r["status"][:80]) for r in R if r["status"] != "ok"], "| host factor", sorted({r["F"] for r in R}))

A.cases_nb = A.cases
if __name__ == "__main__":
    if sys.argv[1] == "one": A.one(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    elif sys.argv[1] == "list": json.dump(seeds(), open(SEEDS, "w")); print(open(SEEDS).read())
    else: globals()[sys.argv[1]]()
