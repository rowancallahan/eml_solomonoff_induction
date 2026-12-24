"""Grades the test of notes/start_fix.patch by the marks of notes/start_fix.md.   AUD = checkout of grid-audit fe7d0cb2, GL = of grid-linear 91c6611b   python diag/start_grade.py main OUT ROWS.jsonl.. | vasst OUT ROWS.. (needs VD = folder of vasst_data.py; report only) | test
Nothing is graded unless every row is there once.  Right, errors, size: the audit's grader (laws120_grade, family_grade); intervals: its posterior.py, flat."""
import os, sys, json, multiprocessing, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); A = os.environ["AUD"]; os.environ.setdefault("NL", "/nonexistent"); os.chdir(os.environ["GL"]); sys.path[:0] = [f"{A}/audit", os.environ["GL"], HERE]
import laws120_grade as L, new_law_run as R, new_laws as NL, posterior as PO, start_drive as D
lo, hi = (lambda z: float(np.percentile(z, 10))), (lambda z: float(np.percentile(z, 90)))
def rows(what, files):
    Q = [json.loads(l) for f in files for l in open(f)]; want = sorted((b, s, m) for b, s, V in D.todo(what, "0/1") for m in V); assert sorted((r["block"], r["seed"], r["method"]) for r in Q) == want, "rows missing or double: nothing is graded"
    assert all(r["code"] == [c[:16] for c in D.CODE[r["method"]]] for r in Q) and len({r["driver"] for r in Q}) == 1 and all(abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2 for r in Q); D.sound(Q); return Q
def law(a): r, T = a; q = L.one(("ours", r, T)); return q | dict(block=r["block"], arm=r["method"], first_alone=any(p["first_alone"] for p in r.get("peels", [])))
def fam(r): import family_grade as FG; return FG.one(r | dict(arm=r["method"])) | dict(block="fam400", overlong=False, first_alone=any(p["first_alone"] for p in r.get("peels", [])))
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
OUT = ("met", "harm shown", "not shown")
def read(met, harm): assert not (met and harm); return OUT[0] if met else OUT[1] if harm else OUT[2]  # harm shown: the whole 80% interval is on the wrong side of the limit
def medians(X, Y, f):  # bootstrap over sets of f(median time of the one, of the other)
    a, b = (np.array([q["secs"] for q in P]) for P in (X, Y)); i = np.random.default_rng(0).integers(0, len(a), (4000, len(a))); return f(np.median(a[i], 1), np.median(b[i], 1))
def family(N, X):  # the five limits of sine_grade.harm (which must agree), with intervals; N main-next, X repaired
    import sine_grade as SG, io, contextlib; v = lambda P, k: np.array([float(q[k]) for q in P]); d = lambda k: v(X, k) - v(N, k); n = v(N, "mild").sum(); r = PO.rate(v(X, "right") > 0, v(N, "right") > 0); h = PO.error(d("mild_found") * len(N) / n); f = PO.error(d("false_sym")); e = PO.error(d("mse_in")); t = np.median(v(X, "secs")) - np.median(v(N, "secs")); T = medians(X, N, np.subtract)
    with contextlib.redirect_stdout(io.StringIO()): S = SG.harm(*({q["seed"]: q for q in P} for P in (N, X)))
    M = {"4a family right terms: lower end above -3 points": (lo(r) > -.03, hi(r) <= -.03, r), "4b hidden small terms: at most 3 of 100 fewer": (d("mild_found").sum() / n >= -.03, hi(h) < -.03, h), "4c false symbolic terms: at most 3 more per 100 sets": (f"{d('false_sym').mean():.9f}" <= "0.030000000" if d("false_sym").mean() > 0 else True, lo(f) > .03, f), "4d median time: at most 10 s more": (t <= 10, lo(T) > 10, T), "4e squared error: upper end of the rise below .01": (hi(e) < .01, lo(e) >= .01, e)}
    assert [bool(m[0]) for m in M.values()] == list(S.values()), ("not the audit's limits", M, S); return {k: (read(bool(a), bool(b)), f"80% [{lo(z):+.3f}, {hi(z):+.3f}]") for k, (a, b, z) in M.items()}
def verdict(M):  # {mark: outcome} -> the reading fixed in notes/start_fix.md
    V = list(M.values()); two = next(v for k, v in M.items() if k.startswith("2 ")); return "PASSED" if all(v in ("met", "not testable") for v in V) and two == "met" else "MARKS MET, BUT THE CURE WAS NOT TESTABLE" if all(v in ("met", "not testable") for v in V) else "NOT PASSED: HARM SHOWN" if "harm shown" in V else "NO HARM SHOWN, MARK 2 MET, NOT ALL SHOWN: to the owner as exactly that" if two == "met" else "NOT PASSED: THE CURE IS NOT SHOWN"
def marks(Q):
    M = {}; pts = lambda z: f"80% [{100 * lo(z):+.1f}, {100 * hi(z):+.1f}] points"; er = lambda z: f"80% [{lo(z):+.4f}, {hi(z):+.4f}]"
    r, e, _, X, Y = compare(Q, "n1800", "fix", "old"); M["1a right answers against a331ec8, 1,800 rows: lower end above -3 points"] = read(lo(r) > -.03, hi(r) <= -.03), pts(r); M["1b squared error against a331ec8: upper end of the rise below .01"] = read(hi(e) < .01, lo(e) >= .01), er(e)
    compare(Q, "n1800", "next", "old"); _, _, _, X, N = compare(Q, "n1800", "fix", "next"); lost = [i for i, (n, o) in enumerate(zip(N, Y)) if o["right"] and not n["right"]]; back = sum(X[i]["right"] for i in lost); net = sum(x["right"] for x in X) - sum(n["right"] for n in N)
    M["2 where main-next loses: at least half right again, and more right answers in all"] = ("not testable" if len(lost) < 3 else read(2 * back >= len(lost) and net > 0, False)), f"{back} of {len(lost)} right again, {net:+d} in all"
    r, e, t, X, N = compare(Q, "sin200", "fix", "next"); k = sum(x["right"] for x in X) - sum(n["right"] for n in N); T = medians(X, N, np.divide); M["3a sin / cos at 300 rows: at most 3 right answers fewer"] = read(k >= -3, k < -3 and hi(r) * len(X) < -3), f"{k:+d}"; M["3b ... lower end above -3 points"] = read(lo(r) > -.03, hi(r) <= -.03), pts(r); M["3c ... upper end of the rise in error below .01"] = read(hi(e) < .01, lo(e) >= .01), er(e); M["3d ... median time at most +10%"] = read(t <= 1.1, t > 1.1 and lo(T) > 1.1), f"ratio {t:.2f}, 80% [{lo(T):.2f}, {hi(T):.2f}]"
    *_, X, N = compare(Q, "fam400", "fix", "next"); M |= family(N, X); print(); [print(f"MARK {k}: {v.upper()}   {z}") for k, (v, z) in M.items()]; M = {k: v for k, (v, _) in M.items()}; print("->", verdict(M)); return M
def grade(files):
    Q = rows("main", files); B = {}
    for b in ("n1800", "sin200"):
        z = f"{HERE}/../data_start/{b}_full.npz"; t = z[:-4] + "_truths.json"
        Z = np.load(z)
        for m in json.load(open(t)):
            if m["seed"] in D.J["seeds"][b]: B[b, m["seed"]] = T = dict(meta={k: v for k, v in m.items() if k not in ("truth", "sha256")}, truth=m["truth"], sha256=m["sha256"], **{k: Z[f"{m['seed']}_{k}"] for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); assert NL.digest(T) == m["sha256"]
    P = [r for r in Q if r["block"] != "fam400"]; off = [(r["block"], r["method"], r["seed"]) for r in P if r["status"] == "ok" and not R.reproduces(r | dict(method="ours"), B[r["block"], r["seed"]])]; assert not off, ("printed equation is not the fit", off)
    with multiprocessing.Pool(4) as p: return Q, p.map(law, [(r, B[r["block"], r["seed"]]) for r in P], chunksize=4) + p.map(fam, [r for r in Q if r["block"] == "fam400"], chunksize=4)
def main(out, files): Q, G = grade(files); open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); marks(G); starts(Q); scan_cost(Q)
def vg(r):
    import vasst_data as V; return r | dict(right=False, mse_in=1., mse_ex=1.) if r["status"] != "ok" else r | V.grade("paper", V.PAPER[r["seed"]], r["expr"])
def vasst(out, files):
    sys.path.append(os.environ["VD"]); Q = rows("vasst", files); N = D.J["vasst_names"]
    with multiprocessing.Pool(4) as p: G = p.map(vg, Q)
    open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); print("right of 15 | " + " | ".join(D.ARMS["vasst"])); [print(q, *(sum(bool(g["right"]) for g in G if g["method"] == m and N[g["seed"]].startswith(q + "/")) for m in D.ARMS["vasst"])) for q in dict.fromkeys(n.split("/")[0] for n in N)]; starts(Q); scan_cost(Q)
def test():  # the truths as answers, then made wrong: the marks must turn
    rng = np.random.default_rng(0); Q = []
    for b in ("n1800", "sin200"):
        z = f"{HERE}/../data_start/{b}_full"; T = {t["seed"]: t["truth"] for t in json.load(open(z + "_truths.json"))}; Z = np.load(z + ".npz")
        for s in D.J["seeds"][b]:
            X, y = Z[f"{s}_X"], Z[f"{s}_y"]; e = str(NL.sym(T[s])); import sympy as sp; mu = sp.lambdify(sp.symbols(f"x1:{X.shape[1] + 1}", positive=True), NL.sym(T[s]), "numpy")(*X.T); [Q.append((b, s, m, e, float(np.mean((mu - y) ** 2)))) for m in D.ARMS[b]]
    import family as F; [Q.append(("fam400", s, m, F.draw(s)["truth"], 0.)) for s in D.J["seeds"]["fam400"] for m in D.ARMS["fam400"]]; st = lambda m: [dict(noise="normal", first_alone=False, none_begun=False, scan=0., starts=[("first", 50., 5., 3, 0, 1., 2.)] + ([("scan", 40., 9., 5, 4, 1., 2.)] if m != "old" else []))]
    Q = [dict(block=b, seed=s, method=m, expr=e, mse_train=q, status="ok", secs=50., N=1800 if b == "n1800" else 300, p=3, budget=110., scan=9., host="t", shard="0/1", host_factor=1., host_factor_after=1., driver="t", code=[c[:16] for c in D.CODE[m]], peels=st(m)) for b, s, m, e, q in Q]
    f = "/tmp/start_test.jsonl"; w = lambda Q: open(f, "w").write("".join(json.dumps(r) + "\n" for r in Q)); w(Q); G = grade([f])[1]; bad = [(q["block"], q["arm"], q["seed"]) for q in G if not q["right"]]; print("truths not graded right:", bad); assert not bad and all(q["mse_in"] < 1e-9 for q in G)
    M = marks(G); assert M["2 where main-next loses: at least half right again, and more right answers in all"] == "not testable" and set(M.values()) == {"met", "not testable"} and len(M) == 12; starts(Q); scan_cost(Q); wr = lambda G, b, m, n: [q | (dict(right=False, mse_in=.3) if (q["block"], q["arm"]) == (b, m) and q["seed"] in D.J["seeds"][b][:n] else {}) for q in G]; sys.stdout = open(os.devnull, "w")
    C = dict(harm=wr(G, "n1800", "fix", 24), cured=wr(G, "n1800", "next", 24), unclear=wr(wr(G, "n1800", "next", 24), "n1800", "fix", 5), sin=wr(wr(G, "n1800", "next", 24), "sin200", "fix", 24), family=wr(wr(G, "n1800", "next", 24), "fam400", "fix", 40), slow=[q | dict(secs=q["secs"] * (1.3 if q["arm"] == "fix" and q["block"] == "sin200" else 1)) for q in wr(G, "n1800", "next", 24)]); O = {k: marks(v) for k, v in C.items()}; sys.stdout = sys.__stdout__; [print(k, list(v.values()), verdict(v)) for k, v in O.items()]; V = {k: verdict(v) for k, v in O.items()}
    assert V["cured"] == "PASSED" and V["unclear"].startswith("NO HARM SHOWN") and all(V[k] == "NOT PASSED: HARM SHOWN" for k in ("harm", "sin", "family", "slow"))
    w(Q[1:]); ok = False
    try: grade([f])
    except AssertionError as x: ok = "missing" in str(x)
    assert ok; print("TEST OK")
if __name__ == "__main__": c, *a = sys.argv[1:]; test() if c == "test" else dict(main=main, vasst=vasst)[c](os.path.abspath(a[0]), [os.path.abspath(f) for f in a[1:]])
