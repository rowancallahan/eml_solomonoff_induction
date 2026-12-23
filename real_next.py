"""The new version once on the 103 MEASURED development sets; comparisons fixed before the run: notes/real_next.md. ONE fit per fold gives the equation and "many small effects"; splits, rows and budget as in real_cv.py / real_new.py; the other methods come from results/real_runs.csv.
usage: CODE=checkout (new version + patches/dense4.patch) HOST=.. WT=.. [NPROC=3] python real_next.py run k/n -> results/real_next/HOST.jsonl (resumable; a fit that is not ok stops the run); python real_next.py report"""
import os, sys, json, glob, csv, hashlib, collections
MORE = {e["name"] for e in json.load(open("data/real_sets/more_clean.json"))}; os.environ["OLD"] = "1"; os.environ.pop("MORE", None)
if sys.argv[1] == "one" and sys.argv[2] in MORE: os.environ["MORE"] = "1"  # read by real_new.py
import real_new as D, real_cv as C, numpy as np; from real_table import SIM
OUT, FILES = "results/real_next", "model.py infer.py icept.py bench_unified.py graph_eml.py".split(); cv = C.split
def sets(): S = sorted((set(C.NAMES) - SIM) | set(D.dev()) | {e["name"] for e in D.S.EXTRA} | MORE); assert len(S) == 103; return S
def code(): return hashlib.sha256(b"".join(open(f"{os.environ['CODE']}/{f}", "rb").read() for f in FILES)).hexdigest()[:16]
def both(X, y, B):
    sys.path.insert(0, os.environ["CODE"]); import bench_unified as U, graph_eml as G; assert all(os.path.samefile(os.path.dirname(m.__file__), os.environ["CODE"]) for m in (U, G)); _, r = U.fit(X, y, "normal", budget=.92 * B); st, (s, nats) = r["st"], r["dense"]
    return {"equation": (lambda Z: U.pred(st, Z), dict(key=U.key(st), v=st.v.tolist(), noise=r["noise"], K=len(st.trees), logZ=float(r["logZ"]), nats=float(nats), ln=int(s.top), rss_gb=round(__import__("resource").getrusage(0).ru_maxrss / 2 ** 20, 2))), "dense": (lambda Z: U.pred(s, Z), {})}
C.both, C.split, C.__file__ = both, lambda n, s: cv(n, s) if n in C.NAMES else D.split(n, s), os.path.abspath(__file__)
def run(part):
    from multiprocessing.pool import ThreadPool; k, n = map(int, part.split("/")); os.makedirs(OUT, exist_ok=True); f = f"{OUT}/{os.environ['HOST']}.jsonl"; h = code(); R = [json.loads(l) for l in open(f)] if os.path.exists(f) else []; assert all(r["code"] == h for r in R); done = {(r["dataset"], r["split"]) for r in R}
    J = [j for j in [(s, f"f{i}") for i in range(5) for s in sets()][k::n] if j not in done]
    with ThreadPool(int(os.environ.get("NPROC", 3))) as P, open(f, "a") as o:
        with ThreadPool(4) as Q: F = C.cal(Q)
        print("host factor", round(F, 3), len(J), "fits, code", h, flush=True)
        for r in P.imap_unordered(C.go, [(*j, "both", F) for j in J]): assert r["status"] == "ok", r; o.write(json.dumps(r | dict(code=h)) + "\n"); o.flush()
    assert len({(r["dataset"], r["split"]) for r in map(json.loads, open(f))}) == len(done) + len(J); print("PART", part, "DONE", flush=True)
def job(n):  # -> squared and absolute error of the set for equation, dense, and the one with the higher evidence
    os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if n in MORE else {}; import importlib; importlib.reload(D); from real_csv import ours; from real_more_report import length
    R = {r["split"]: r for f in glob.glob(f"{OUT}/*.jsonl") for r in map(json.loads, open(f)) if r["dataset"] == n}; assert len(R) == 5, n; A, B, L, W = collections.Counter(), np.zeros(2), [], 0
    for s, r in R.items():
        X, y, Z, z = C.split(n, s); o = r["out"]["equation"]; q = {m: np.array(r["out"][m]["pred"], float) for m in ("equation", "dense")}; win = o["nats"] > 0; q["with the line"] = q["dense" if win else "equation"]; b = np.array([((z - y.mean()) ** 2).sum(), np.abs(z - np.median(y)).sum()]); B += b; W += win; L.append(length(ours(o).replace("**2", " ^ 2")))
        for m, p in q.items(): A[m] = A[m] + (np.array([((p - z) ** 2).sum(), np.abs(p - z).sum()]) if np.isfinite(p).all() else b)
    w = {s: len(C.split(n, s)[3]) for s in R}; return n, {m: v / B for m, v in A.items()}, float(np.median(L)), W, w
def report():
    from multiprocessing import get_context; sys.path.append("audit"); import posterior as P
    with get_context("spawn").Pool(int(os.environ.get("NPROC", 3))) as Q: N = {n: r for n, *r in Q.map(job, sets())}
    G = collections.defaultdict(list); [G[r["set"], r["method"]].append(r) for r in csv.DictReader(open("results/real_runs.csv")) if r["set"] in N]; T = {r["set"]: r for f in ("", "_more") for r in json.load(open(f"results/real_tags{f}.json"))}; E = {n: dict(r[0]) for n, r in N.items()}; L = {n: {"equation": r[1]} for n, r in N.items()}
    M = dict(ours="old equation", more_evidence="old, with the line", operon_mdl="Operon", pysr_pick="PySR", tabpfn="TabPFN", gbm="boosting", ridge="ridge", lasso="lasso", boom_all="spike and slab")
    base = {(r["set"], r["fold"]): (float(r["mse"]) / float(r["rel_mse"]), float(r["mae"]) / float(r["rel_mae"])) for v in G.values() for r in v if r["mse"] and float(r["rel_mse"]) and float(r["rel_mae"])}
    for n in E:
        for m, t in M.items():
            v = G[n, m]; assert len(v) == 5; w = [N[n][3][f"f{r['fold']}"] for r in v]; b = [base[n, r["fold"]] for r in v]; E[n][t] = np.array([sum(k * (float(r[e]) if r[e] else c[i]) for k, r, c in zip(w, v, b)) / sum(k * c[i] for k, c in zip(w, b)) for i, e in enumerate(("mse", "mae"))]); L[n][t] = np.median([float(r["size"]) for r in v if r["size"]] or [np.nan])
    c = lambda m, i, S: np.array([min(1., E[n][m][i]) for n in S]); A = list(E); cells = {"all": A} | {f"{'wide' if w else 'not wide'}, {t}": S for w in (1, 0) for t in ("sparse", "dense", "unclear", "nls") if (S := [n for n in A if (int(T[n]["wide"]), T[n]["tag"]) == (w, t)])}
    O = ["equation", "with the line", *M.values()]; print(f"{len(A)} sets; the line leads in {sum(r[2] for r in N.values())} of {5 * len(A)} folds")
    for i, e in enumerate(("squared", "absolute")):
        print(f"\n### {e} error\n\n| method | " + " | ".join(f"{k} ({len(S)})" for k, S in cells.items()) + " |\n|---|" + "---|" * len(cells)); [print(f"| {m} | " + " | ".join(f"{c(m, i, S).mean():.3f}" for S in cells.values()) + " |") for m in O]
        print("\n| new | gain over | " + P.HEAD.replace("improvement", "median") + " |\n|---|---|---|---|---|---|---|"); [print(f"| {a} | {b} | " + P.show(P.error(c(b, i, A) - c(a, i, A)), "error", .8) + " |") for a in O[:2] for b in (O[1:] if a == O[0] else O[2:])]
    print("\n| length, median of sets | |\n|---|---|"); [print(f"| {t} | {np.nanmedian([L[n][t] for n in A]):.0f} |") for t in ("equation", "old equation", "Operon", "PySR")]
    d = c("old equation", 0, A) - c("equation", 0, A); k = np.argsort(d); print("\nlargest losses and gains of the new equation, squared:", [(A[j], round(float(d[j]), 3)) for j in [*k[:5], *k[-5:]]])
if __name__ == "__main__": C.one(*sys.argv[2:5], float(sys.argv[5])) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
