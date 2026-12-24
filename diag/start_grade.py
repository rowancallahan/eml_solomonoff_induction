"""Grades the test of notes/start_fix.patch by the marks of notes/start_fix.md.   AUD = checkout of grid-audit cf1c1fc, GL = of grid-linear 91c6611b   python diag/start_grade.py main OUT ROWS.jsonl.. | vasst OUT ROWS.. (needs VD = folder of vasst_data.py; report only) | test
Nothing is graded unless every row is there once.  Right, errors, size: the audit's grader (laws120_grade, family_grade); intervals: its posterior.py, flat."""
import os, sys, json, multiprocessing, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ["AUD"]; os.environ.setdefault("NL", "/nonexistent"); os.chdir(os.environ["GL"]); sys.path[:0] = [f"{A}/audit", os.environ["GL"], HERE]
import laws120_grade as L, new_law_run as R, new_laws as NL, posterior as PO, start_drive as D
lo, hi = (lambda z: float(np.percentile(z, 10))), (lambda z: float(np.percentile(z, 90)))
def rows(what, files):
    Q = [json.loads(l) for f in files for l in open(f)]; want = sorted((b, s, m) for b, s, V in D.todo(what, "0/1") for m in V); assert sorted((r["block"], r["seed"], r["method"]) for r in Q) == want, "rows missing or double: nothing is graded"
    assert all(r["code"] == [c[:16] for c in D.CODE[r["method"]]] for r in Q) and len({r["driver"] for r in Q}) == 1 and all(abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2 for r in Q); return Q
def law(a): r, T = a; q = L.one(("ours", r, T)); return q | dict(block=r["block"], arm=r["method"], first_alone=any(p["first_alone"] for p in r.get("peels", [])))
def fam(r): import family_grade as FG; return FG.one(r | dict(arm=r["method"])) | dict(block="fam200", overlong=False, first_alone=any(p["first_alone"] for p in r.get("peels", [])))
def pair(Q, b, x, y): V = {(q["arm"], q["seed"]): q for q in Q if q["block"] == b}; K = sorted(s for a, s in V if a == x); return [V[x, s] for s in K], [V[y, s] for s in K]  # x against y
def starts(rows):  # which starts were reached, by version
    print("\n| block | version | fits | no start begun in time | first start alone used the limit | median s of computing the scan | scan's sum among the starts | ... never begun in time | median s of the scan's sum | median s of all starts before it |\n|" + "---|" * 10)
    for b in dict.fromkeys(r["block"] for r in rows):
        for m in D.ARMS[b]:
            P = [r["peels"][:1] + [p for p in r["peels"][1:] if p["noise"] != r["peels"][0]["noise"]][:1] for r in rows if r["block"] == b and r["method"] == m and r["status"] == "ok"]; P = [p for q in P for p in q]  # the first peel per noise model
            s = [[(i, t) for i, t in enumerate(p["starts"]) if t[0] == "scan"][:1] for p in P]; w = [t[2] for q in s for _, t in q]; e = [sum(t[2] for t in p["starts"][:q[0][0]]) for p, q in zip(P, s) if q]; print(f"| {b} | {m} | {len(P)} | {sum(p['none_begun'] for p in P)} | {sum(p['first_alone'] for p in P)} | {np.median([p['scan'] for p in P]):.1f} | {len(w)} | {sum(q[0][1][1] <= 0 for q in s if q)} | {np.median(w) if w else 0:.1f} | {np.median(e) if e else 0:.1f} |")
def scan_cost(rows):  # seconds of computing the scan (both noise models), as measured and as a share of the limit
    print("\n| rows N | inputs | version | fits | median s | 90% | largest | median share of the limit | 90% | largest | over half of the limit |\n|" + "---|" * 11); G = {}
    for r in rows:
        if r["status"] == "ok" and r["method"] != "old": n = next(c for c in (100, 300, 1000, 1799, 10 ** 9) if r["N"] <= c); G.setdefault((n, "1-4" if r["p"] <= 4 else "5-12" if r["p"] <= 12 else "> 12", r["method"]), []).append((r["scan"], r["scan"] / r["budget"]))
    for (n, p, m), v in sorted(G.items()): a, b = np.array(v).T; print(f"| {'1,800 and more' if n == 10 ** 9 else f'up to {n:,}'} | {p} | {m} | {len(v)} | {np.median(a):.1f} | {np.percentile(a, 90):.1f} | {a.max():.1f} | {np.median(b):.0%} | {np.percentile(b, 90):.0%} | {b.max():.0%} | {(b > .5).sum()} |")
def compare(Q, b, x, y):
    X, Y = pair(Q, b, x, y); v = lambda P, k: np.array([float(q[k]) for q in P]); r, e = PO.rate(v(X, "right") > 0, v(Y, "right") > 0), PO.error(v(X, "mse_in") - v(Y, "mse_in")); t = float(np.median(v(X, "secs")) / np.median(v(Y, "secs")))
    print(f"\n{b}: {x} against {y}, {len(X)} sets\nright {v(Y, 'right').sum():.0f} -> {v(X, 'right').sum():.0f}, only {x} {((v(X, 'right') > v(Y, 'right'))).sum()}, only {y} {((v(X, 'right') < v(Y, 'right'))).sum()}, change in points {100 * np.median(r):+.1f} [{100 * lo(r):+.1f}, {100 * hi(r):+.1f}] (80%)\nerror {v(Y, 'mse_in').mean():.4f} -> {v(X, 'mse_in').mean():.4f}, rise {np.median(e):+.4f} [{lo(e):+.4f}, {hi(e):+.4f}] | overlong {v(Y, 'overlong').sum():.0f} -> {v(X, 'overlong').sum():.0f} | failed {v(Y, 'failed').sum():.0f} -> {v(X, 'failed').sum():.0f} | median s {np.median(v(Y, 'secs')):.1f} -> {np.median(v(X, 'secs')):.1f}")
    return r, e, t, X, Y
def marks(Q):
    import sine_grade as SG; M = {}
    r, e, _, X, Y = compare(Q, "n1800", "fix", "old"); M["1a right answers against a331ec8, 1,800 rows: lower end above -3 points"] = lo(r) > -.03; M["1b squared error against a331ec8: upper end of the rise below .01"] = hi(e) < .01
    compare(Q, "n1800", "next", "old"); _, _, _, X, N = compare(Q, "n1800", "fix", "next"); lost = [i for i, (n, o) in enumerate(zip(N, Y)) if o["right"] and not n["right"]]; back = sum(X[i]["right"] for i in lost); net = sum(x["right"] for x in X) - sum(n["right"] for n in N); print(f"laws a331ec8 has right and main-next loses: {len(lost)}, of them right again: {back}")
    M["2 where main-next loses: at least half right again, and more right answers in all"] = bool(2 * back >= len(lost) and net > 0) if len(lost) >= 3 else "NOT TESTABLE (fewer than 3 such laws)"
    r, e, t, X, N = compare(Q, "sin100", "fix", "next"); M["3a sin / cos at 300 rows: at most 3 right answers fewer"] = sum(x["right"] for x in X) >= sum(n["right"] for n in N) - 3; M["3b ... lower end above -3 points"] = lo(r) > -.03; M["3c ... upper end of the rise in error below .01"] = hi(e) < .01; M["3d ... median time at most +10%"] = t <= 1.1
    print(); f = SG.harm(*({q["seed"]: q for q in P} for P in pair(Q, "fam200", "next", "fix"))); M["4 family sets: no harm, all five limits"] = all(f.values())
    print(); [print(f"MARK {k}: {v if isinstance(v, str) else 'met' if v else 'MISSED'}") for k, v in M.items()]; print("->", "PASSED" if all(v is True or isinstance(v, str) for v in M.values()) else "NOT PASSED"); return M
def grade(files):
    Q = rows("main", files); B = {}
    for b, z, t in (("n1800", f"{HERE}/../data_start/n1800_full.npz", f"{HERE}/../data_start/n1800_full_truths.json"), ("sin100", f"{A}/data_new_laws/laws240_full.npz", f"{A}/data_new_laws/laws240_truths.json")):
        Z = np.load(z)
        for m in json.load(open(t)):
            if m["seed"] in D.J["seeds"][b]: B[b, m["seed"]] = T = dict(meta={k: v for k, v in m.items() if k not in ("truth", "sha256")}, truth=m["truth"], sha256=m["sha256"], **{k: Z[f"{m['seed']}_{k}"] for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); assert NL.digest(T) == m["sha256"]
    P = [r for r in Q if r["block"] != "fam200"]; off = [(r["block"], r["method"], r["seed"]) for r in P if r["status"] == "ok" and not R.reproduces(r | dict(method="ours"), B[r["block"], r["seed"]])]; assert not off, ("printed equation is not the fit", off)
    with multiprocessing.Pool(4) as p: return Q, p.map(law, [(r, B[r["block"], r["seed"]]) for r in P], chunksize=4) + p.map(fam, [r for r in Q if r["block"] == "fam200"], chunksize=4)
def main(out, files): Q, G = grade(files); open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); marks(G); starts(Q); scan_cost(Q)
def vg(r):
    import vasst_data as V; return r | dict(right=False, mse_in=1., mse_ex=1.) if r["status"] != "ok" else r | V.grade("paper", V.PAPER[r["seed"]], r["expr"])
def vasst(out, files):
    sys.path.append(os.environ["VD"]); Q = rows("vasst", files); N = D.J["vasst_names"]
    with multiprocessing.Pool(4) as p: G = p.map(vg, Q)
    open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); print("right of 15 | " + " | ".join(D.ARMS["vasst"])); [print(q, *(sum(bool(g["right"]) for g in G if g["method"] == m and N[g["seed"]].startswith(q + "/")) for m in D.ARMS["vasst"])) for q in dict.fromkeys(n.split("/")[0] for n in N)]; starts(Q); scan_cost(Q)
def test():  # the truths as answers, then made wrong: the marks must turn
    rng = np.random.default_rng(0); Q = []
    for b, z in (("n1800", f"{HERE}/../data_start/n1800_full"), ("sin100", f"{A}/data_new_laws/laws240")):
        T = {t["seed"]: t["truth"] for t in json.load(open(z + "_truths.json"))}
        for s in D.J["seeds"][b]:
            X, y = np.load((z if b == "n1800" else z + "_full") + ".npz")[f"{s}_X"], np.load((z if b == "n1800" else z + "_full") + ".npz")[f"{s}_y"]; e = str(NL.sym(T[s])); import sympy as sp; mu = sp.lambdify(sp.symbols(f"x1:{X.shape[1] + 1}", positive=True), NL.sym(T[s]), "numpy")(*X.T); [Q.append((b, s, m, e, float(np.mean((mu - y) ** 2)))) for m in D.ARMS[b]]
    import family as F; [Q.append(("fam200", s, m, F.draw(s)["truth"], 0.)) for s in D.J["seeds"]["fam200"] for m in D.ARMS["fam200"]]; st = lambda m: [dict(noise="normal", first_alone=False, none_begun=False, scan=0., starts=[("first", 50., 5., 3, 0, 1., 2.)] + ([("scan", 40., 9., 5, 4, 1., 2.)] if m != "old" else []))]
    Q = [dict(block=b, seed=s, method=m, expr=e, mse_train=q, status="ok", secs=50., N=1800 if b == "n1800" else 300, p=3, budget=110., scan=9., host="t", shard="0/1", host_factor=1., host_factor_after=1., driver="t", code=[c[:16] for c in D.CODE[m]], peels=st(m)) for b, s, m, e, q in Q]
    f = "/tmp/start_test.jsonl"; w = lambda Q: open(f, "w").write("".join(json.dumps(r) + "\n" for r in Q)); w(Q); G = grade([f])[1]; bad = [(q["block"], q["arm"], q["seed"]) for q in G if not q["right"]]; print("truths not graded right:", bad); assert not bad and all(q["mse_in"] < 1e-9 for q in G)
    M = marks(G); assert sum(v is False for v in M.values()) == 0 and isinstance(M["2 where main-next loses: at least half right again, and more right answers in all"], str); starts(Q); scan_cost(Q); wr = lambda G, b, m, n: [q | (dict(right=False, mse_in=.3) if (q["block"], q["arm"]) == (b, m) and q["seed"] in D.J["seeds"][b][:n] else {}) for q in G]; sys.stdout = open(os.devnull, "w")
    a = list(marks(wr(G, "n1800", "fix", 20)).values()); b = list(marks(wr(G, "n1800", "next", 20)).values()); c = list(marks(wr(G, "sin100", "fix", 5)).values()); d = list(marks(wr(G, "fam200", "fix", 20)).values()); sys.stdout = sys.__stdout__; print(a, b, c, d, sep="\n"); assert a[:2] == [False, False] and b[2] is True and c[3] is False and d[-1] is False and all(x is not False for x in b)
    w(Q[1:]); ok = False
    try: grade([f])
    except AssertionError as x: ok = "missing" in str(x)
    assert ok; print("TEST OK")
if __name__ == "__main__": c, *a = sys.argv[1:]; test() if c == "test" else dict(main=main, vasst=vasst)[c](os.path.abspath(a[0]), [os.path.abspath(f) for f in a[1:]])
