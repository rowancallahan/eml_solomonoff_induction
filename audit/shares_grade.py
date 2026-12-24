"""Grades the fresh block for the printed shares, once, when all 600 rows are in (rule and mark: notes/shares_block.md).  usage: PYTHONPATH=the frozen code : this directory   shares_grade.py ROWS.jsonl ..      (four files)
The printed numbers are read from the frozen code (bench_unified.RIGHT); every lead is computed again with own code (together_check.ridge)."""
import os; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, multiprocessing, numpy as np
def lead(r):  # own evidence of "many small effects" minus the stored one of the equations
    import family, family_dense, together_check as C; D = (family if r["seed"] < 840_000 else family_dense).draw(r["seed"]); y = D["y"]; y = np.exp((y - y.mean()) / y.std()) if r["log"] else y; ln = r["dense_noise"] == "lognormal"; return C.ridge(D["X"], np.log(y) if ln else y)[0] - (np.log(y).sum() if ln else 0) - r["logZ"]
def share(D, E, nd, ne, rng): p, q = rng.beta(D + .5, nd - D + .5, 40000), rng.beta(E + .5, ne - E + .5, 40000); return D / nd / (D / nd + E / ne) if D + E else np.nan, *np.percentile(p / (p + q), [10, 90])
def grade(R, RIGHT, dense, short, leads=(5, 10, 20)):
    rng = np.random.default_rng(1); bad, new = [], {}; print("| lead above | printed | scale | dense / short | share true [80%] | at least printed - .05 | whole interval above that |\n|" + "---|" * 7)
    for t, q in sorted(RIGHT):
        est = []
        for log in (False, True):
            D, E = (sum(R[log, s]["nats"] > t for s in S) for S in (dense, short)); e, lo, hi = share(D, E, len(dense), len(short), rng); ok = e >= q - .05 - 1e-9; est.append(e if D + E >= 20 else None); bad += [(t, log)] if t in leads and not ok else []
            print(f"| {t} | {q:.2f} | {'log' if log else 'normal'} | {D} / {E} | {e:.2f} [{lo:.2f}, {hi:.2f}] | {'yes' if ok else 'NO'}{'' if t in leads else ' (no mark)'} | {'yes' if lo >= q - .05 else 'no'} |")
        new[t] = min(est) if None not in est else new[max(new)]
    print("MARK", "MET: the printed shares stay" if not bad else f"NOT MET at {bad}: every printed share is replaced by {({t: float(np.floor(100 * min(.95, *[new[u] for u in new if u <= t][-1:])) / 100) for t in new})}"); print("short laws that gave this answer too, of", len(short), {("log" if l else "normal"): sum(R[l, s]["nats"] > 0 for s in short) for l in (False, True)}); return not bad
if __name__ == "__main__":
    import bench_unified as U, shares_fit as F; Q = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; R = {(r["log"], r["seed"]): r for r in Q}; assert len(Q) == len(R) == 600 and set(R) == {(l, s) for l in (False, True) for s in F.SEEDS} and {r["w"] for r in Q} == {.5}, "not complete: nothing is graded"
    with multiprocessing.Pool(4) as P: d = np.abs(np.array(P.map(lead, Q, chunksize=8)) - [r["nats"] for r in Q]); assert d.max() < 1e-8, ("leads differ", d.max())
    print("600 rows, own leads agree to", d.max()); grade(R, U.RIGHT, [s for s in F.SEEDS if s >= 840_000], [s for s in F.SEEDS if s < 840_000])
