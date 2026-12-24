"""Grades the time patch by notes/time_patch.md.   AUD, GL, NL as start_grade.py / time_drive.py; CHOSEN = tA | tB
python diag/time_grade.py dev OUT ROWS.jsonl.. (rule of the choice) | main OUT FULL.npz TRUTHS.json ROWS.. (the marks) | test
Every answer is graded by its equation, whatever its time; "late = failure" (after 125 reference s: not right, error 1) is applied afterwards."""
import os, sys, json, multiprocessing, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = [os.path.abspath(a) for a in sys.argv[2:]]
import time_drive as T, start_grade as S; D, PO, R, lo, hi = S.D, S.PO, S.R, S.lo, S.hi; assert D.todo is T.todo; R.LIMIT = 1e9; import family_grade as FG; FG.LIMIT = 1e9
LATE = 125; late = lambda G: [q | dict(right=False, mse_in=1.) if q["secs"] > LATE else q for q in G]
def bank(full, truths, block, n=None):
    Z, B = np.load(full), {}
    for m in json.load(open(truths)):
        t = dict(meta={k: v for k, v in m.items() if k not in ("truth", "sha256")}, truth=m["truth"], sha256=m["sha256"], **{k: Z[f"{m['seed']}_{k}"] for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); assert S.NL.digest(t) == m["sha256"]; B[block, m["seed"]] = t | dict(X=t["X"][:n], y=t["y"][:n])
    return B
def grade(what, files, B):
    Q = S.rows(what, files); bad = [(r["method"], r["block"], r["seed"], r["status"]) for r in Q if r["status"] != "ok"]; print("crashed fits (wrong, error 1):", bad); assert all(100 * sum(b[0] == m for b in bad) <= sum(r["method"] == m for r in Q) for m in {r["method"] for r in Q}), "over 1% crashed: the test stops"
    P = [r for r in Q if r["block"] != "fam400"]; off = [(r["block"], r["method"], r["seed"]) for r in P if r["status"] == "ok" and not R.reproduces(r | dict(method="ours"), B[r["block"], r["seed"]])]; assert not off, ("printed equation is not the fit", off)
    with multiprocessing.Pool(4) as p: return Q, p.map(S.law, [(r, B[r["block"], r["seed"]]) for r in P], chunksize=4) + p.map(S.fam, [r for r in Q if r["block"] == "fam400"], chunksize=4)
def lates(G): print("\nlate answers:", {f"{b} {m}": sum(q["secs"] > LATE for q in G if (q["block"], q["arm"]) == (b, m)) for b, m in dict.fromkeys((q["block"], q["arm"]) for q in G)})
def dev(out, *files):
    H = f"{HERE}/../data_start/n1800_full"; Q, G = grade("dev", files, bank(H + ".npz", H + "_truths.json", "n1800")); open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); lates(G); f = lambda G, m, k: np.array([float(q[k]) for q in G if q["arm"] == m])
    for name, X in (("late = failure", late(G)), ("equation alone", G)): print(f"\n## {name}"); S.compare(X, "n1800", "tB", "tA")
    L = late(G); r = {m: f(L, m, "right").sum() for m in ("tA", "tB")}; e = {m: f(L, m, "mse_in").mean() for m in r}; a, b = r["tA"], r["tB"]; c = "tA" if a - b >= 4 else "tB" if b - a >= 4 else min(e, key=e.get) if abs(e["tA"] - e["tB"]) > .005 else "tA"
    ok = r[c] >= 131 and f(G, c, "right").sum() >= 138; print(f"\nright {r}, error {e}\nCHOSEN {c}; right {r[c]:.0f} (main-next 131), by the equation {f(G, c, 'right').sum():.0f} (138): {'the test can be asked for' if ok else 'NO TEST IS ASKED FOR'}"); S.starts(Q); S.scan_cost(Q); return c, ok
def marks(G):
    L, M = late(G), {}; pt = lambda z: f"80% [{100 * lo(z):+.1f}, {100 * hi(z):+.1f}] points"; er = lambda z: f"80% [{lo(z):+.4f}, {hi(z):+.4f}]"
    def safe(k, Q, b, o): r, e, *_ = S.compare(Q, b, "patch", o); M[k + ", right"] = S.read(lo(r) > -.03, hi(r) <= -.03), pt(r); M[k + ", error"] = S.read(hi(e) < .01, lo(e) >= .01), er(e); return r, e
    print("\n## 1,800 rows, late = failure"); r, e = safe("A not worse than main-next", L, "time1800", "next"); up, down = lo(r) > 0 and np.median(r) >= .03, hi(e) < 0 and np.median(e) <= -.01
    M["A better than main-next"] = S.read(bool(up or down), bool(hi(r) < 0 or lo(e) > 0) and not (up or down)), f"by right answers: {bool(up)}, by error: {bool(down)}"; safe("B not worse than a331ec8", L, "time1800", "old")
    print("\n## 1,800 rows, equation alone"); [safe(f"C equation alone, not worse than {n}", G, "time1800", o) for o, n in (("next", "main-next"), ("old", "a331ec8"))]
    none = {q["seed"] for q in G if q["block"] == "time1800"} - {q["seed"] for q in G if q["block"] == "time1800" and q["secs"] > LATE}; print("\n## 1,800 rows, laws without any late answer (report)"); [S.compare([q for q in G if q["seed"] in none], "time1800", "patch", o) for o in ("next", "old")]
    print("\n## 300 rows, late = failure"); safe("D 300 rows, not worse than main-next", L, "time300", "next"); *_, X, N = S.compare(L, "time300", "patch", "next"); t = S.medians(X, N, np.divide); z = float(np.median([q["secs"] for q in X]) / np.median([q["secs"] for q in N])); M["D 300 rows, median time at most +10%"] = S.read(z <= 1.1, z > 1.1 and lo(t) > 1.1), f"x {z:.2f}, 80% [{lo(t):.2f}, {hi(t):.2f}]"; o3 = S.compare(L, "time300", "patch", "old")
    print("\n## family, late = failure"); *_, X, N = S.compare(L, "fam400", "patch", "next"); M |= {"E" + k[1:]: v for k, v in S.family(N, X).items()}; lates(G); print(); [print(f"MARK {k}: {v.upper()}   {z}") for k, (v, z) in M.items()]; V = {k: v for k, (v, _) in M.items()}; a = V["A better than main-next"]
    r, e, *_ = S.compare(G, "time1800", "patch", "next"); g = (lo(r) > 0 and np.median(r) >= .03) or (hi(e) < 0 and np.median(e) <= -.01); print("CLAIM, if passed:", "better equations" if g else "answers in time more often, equations not shown to be better")
    for k, z, l in (("right", o3[0], (lo(o3[0]) > -.03, hi(o3[0]) <= -.03)), ("error", o3[1], (hi(o3[1]) < .01, lo(o3[1]) >= .01))): print(f"REPORT, no mark: 300 rows against a331ec8, {k}: {S.read(*l)}" + (" -> TO THE OWNER BY NAME" if l[1] else ""))
    w = "PASSED" if set(V.values()) == {"met"} else "NOT PASSED: HARM SHOWN" if "harm shown" in V.values() else "NOT PASSED: not shown to be better" if a != "met" else "BETTER, NO HARM SHOWN, NOT ALL SHOWN: to the owner as exactly that"; print("->", w); return w
def by_law(d):  # d: right answers of the patch less those of a331ec8, per law, as shares of its sets -> the limit "large laws with many rows"
    z = np.random.default_rng(0).dirichlet(np.ones(len(d)), 20000) @ np.array(d); ok = lo(z) > -.03; print(f"VaSST, patch against a331ec8, interval over {len(d)} laws: {100 * np.mean(d):+.1f} points, 80% [{100 * lo(z):+.1f}, {100 * hi(z):+.1f}] -> the limit for large laws with many rows {'is dropped' if ok else 'stays'}"); return ok
def vasst(out, *files):  # after the marks; needs VD
    sys.path.append(os.environ["VD"]); Q = S.rows("vasst", files); N = [n.split("/")[0] for n in D.J["vasst_names"]]
    with multiprocessing.Pool(4) as p: G = p.map(S.vg, Q)
    G = [g | (dict(right=False, mse_in=1.) if g["secs"] > LATE * 200 / 120 else {}) for g in G]; open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); n = lambda m, l: np.mean([bool(g["right"]) for g in G if g["method"] == m and N[g["seed"]] == l]); A = T.ARMS["vasst"]; print("share right |", " | ".join(A)); [print(l, *(f"{n(m, l):.2f}" for m in A)) for l in dict.fromkeys(N)]; by_law([n("patch", l) - n("old", l) for l in dict.fromkeys(N)]); S.starts(Q); S.scan_cost(Q)
def main(out, full, truths, *files): Q, G = grade("test", files, bank(full, truths, "time1800") | bank(full, truths, "time300", 300)); open(out, "w").write("".join(json.dumps(q, default=float) + "\n" for q in G)); marks(G); S.starts(Q); S.scan_cost(Q)
def test():  # the graded rows of the last test under other names: the marks must turn; no closed law is touched
    n = {"n1800": "time1800", "sin200": "time300", "fam400": "fam400"}; G = [q | dict(block=n[q["block"]], arm={"fix": "patch"}.get(q["arm"], q["arm"])) for q in map(json.loads, open(f"{HERE}/../results/start_fix/graded.jsonl"))]; G += [q | dict(arm="old") for q in G if (q["block"], q["arm"]) == ("time300", "next")]; G = [q for q in G if q["arm"] in T.ARMS[q["block"]]]
    same = lambda src: [q | dict(arm=a) for q in G if q["arm"] == src for a in T.ARMS[q["block"]]]; E = [q | dict(secs=50.) for q in same("next")]; hit = lambda Q, b, m, k, **v: [q | (v if (q["block"], q["arm"]) == (b, m) and i % 200 < k else {}) for i, q in enumerate(sorted(Q, key=lambda q: (q["block"], q["arm"], q["seed"])))]
    ex = dict(right=True, mse_in=0.); bad = dict(right=False, mse_in=.3); allr = [q | (ex if q["block"] != "fam400" else {}) for q in E]; o, sys.stdout = sys.stdout, open(os.devnull, "w")
    C = dict(equal=E, better=hit(hit(allr, "time1800", "next", 20, **bad), "time1800", "old", 20, **bad), late=hit(allr, "time1800", "next", 20, secs=130.), worse=hit(allr, "time1800", "patch", 20, **bad), worse300=hit(hit(allr, "time1800", "next", 20, **bad), "time300", "patch", 20, **bad), slower_late=hit(allr, "time1800", "patch", 20, secs=130.)); O = {k: marks(v) for k, v in C.items()}; sys.stdout = o; print(O)
    assert O["better"] == O["late"] == "PASSED" and O["equal"] == "NOT PASSED: not shown to be better" and all(O[k] == "NOT PASSED: HARM SHOWN" for k in ("worse", "worse300", "slower_late")); assert by_law([0.] * 6) and by_law([0., 0., 0., 0., 0., .3]) and not by_law([0., 0., 0., 0., 0., -.5]); print("TEST OK")
if __name__ == "__main__": dict(dev=dev, main=main, vasst=vasst, test=test)[sys.argv[1]](*ARG)
