"""Tests (a) and (b) of notes/theory.md: the stored equations of the open sets ranked again with accurate evidence (evidence.py), no new fits.
python rerank.py run OPEN RULES OUT k/n | rows OPEN RULES ROWS.jsonl OUT*.jsonl | report ROWS.jsonl GRADES.jsonl.. -- OUT*.jsonl       between rows and report: step2_grade.py
run: every finite kept equation within 8 nats of the best, with exp output or a free constant; error above .1 nats: today's score stays.  Arms: a (unit information at the fit), b5 and b25 (Cauchy prior on the constants)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, time, pickle, collections, numpy as np, infer, model as M, evidence as E
ARMS = dict(a="unit", b5=5., b25=25.)
def sets(OPEN, RULES, k=0, n=1):
    Z = {int(q[:-2]): f for f in glob.glob(OPEN + "/*.npz") for q in np.load(f).files if q.endswith("_X")}
    for f in sorted(glob.glob(RULES + "/*.pkl"))[k::n]:
        s = int(os.path.basename(f)[:-4]); R = pickle.load(open(f, "rb")); w = max(R, key=lambda n: R[n]["logZ"]); C = [M.State(*q[:5]) for q in R[w]["kept"] if q[5]]; z = np.load(Z[s])
        if C: yield s, infer.Model(z[f"{s}_X"], z[f"{s}_y"], w), C
if sys.argv[1] == "run":
    k, n = map(int, sys.argv[5].split("/")); o = open(f"{sys.argv[4]}_{k}.jsonl", "w")
    for s, m, C in sets(*sys.argv[2:4], k, n):
        best = max(q.lp for q in C); L = [i for i, q in enumerate(C) if q.lp > best - 8 and (q.top and q.trees or any(map(M.nth, q.trees)))]; r = dict(seed=s, near=len(L), skipped=0, new={a: {} for a in ARMS}, secs={}, failed={}, refit=0., lev={})
        if (m.noise, C[0].top) == ("lognormal", 0) or any((m.noise, C[i].top) == ("lognormal", 0) for i in L): r["skipped"] = len(L); L = []  # ln y noise with linear output: not covered
        for a, prior in ARMS.items():
            t = time.process_time(); F = 0
            for i in L:
                l, e = E.accurate(m, C[i], prior); F += not e <= .1
                if e <= .1: r["new"][a][i] = l
            r["secs"][a] = time.process_time() - t; r["failed"][a] = F
        r["lev"] = {i: C[i].lev for i in L}; print(json.dumps(r, default=float), file=o, flush=True); L and print(s, len(L), {a: round(t, 1) for a, t in r["secs"].items()}, r["failed"], flush=True)
elif sys.argv[1] == "rows":
    from certificate_gain import _text; text = _text(); Q = {q["seed"]: q for f in sys.argv[5:] for q in map(json.loads, open(f))}; o = open(sys.argv[4], "w")
    for s, m, C in sets(*sys.argv[2:4]):
        q = Q[s]; lp = np.array([c.lp for c in C]); i0 = int(np.argmax(lp)); pick = {"base": i0}
        for a in ARMS:
            l = lp.copy()
            for i, v in q["new"][a].items(): l[int(i)] = C[int(i)].lpr + v
            pick[a] = int(np.argmax(l))
        if len(set(pick.values())) > 1:
            for a, i in pick.items(): x = m.icept(C[i]); print(json.dumps(dict(seed=s, arm=a, secs=1., status="ok", expr=text(x.top, x.trees, x.v), eq=("exp: " * C[i].top + " + ".join(map(M.show, C[i].trees))), changed=i != i0, constant=sum(map(M.nth, C[i].trees)))), file=o, flush=True)
else:
    j = sys.argv.index("--"); G = collections.defaultdict(dict); [G[q["seed"]].__setitem__(q["arm"], q) for f in sys.argv[3:j] for q in map(json.loads, open(f))]; Q = [q for f in sys.argv[j + 1:] for q in map(json.loads, open(f))]; n = len(Q); W = collections.defaultdict(dict); [W[q["seed"]].__setitem__(q["arm"], q) for q in map(json.loads, open(sys.argv[2]))]
    print(f"{n} sets; with an equation to score again {sum(q['near'] > 0 for q in Q)}, equations {sum(q['near'] for q in Q)}; not covered (lognormal, linear) {sum(q['skipped'] for q in Q)}\n| arm | changed answers | right terms won : lost | squared error in range, mean change (error) | better : worse by .001 | secs median, all sets / with work, largest | kept today's score (error > .1) | correction, nats: 5%, median, 95% |\n|" + "---|" * 8)
    for a in ARMS:
        C = [s for s in W if W[s][a]["changed"]]; d = np.array([G[s][a]["mse_in"] - G[s]["base"]["mse_in"] for s in C]); full = np.r_[d, np.zeros(n - len(C))]; R = [(G[s][a]["right"], G[s]["base"]["right"]) for s in C]; t = np.array([q["secs"][a] for q in Q]); c = [v - q["lev"][i] for q in Q for i, v in q["new"][a].items()]
        print(f"| {a} | {len(C)} | {sum(x and not y for x, y in R)} : {sum(y and not x for x, y in R)} | {full.mean():+.5f} ({full.std() / n ** .5:.5f}) | {(d < -.001).sum()} : {(d > .001).sum()} | {np.median(t):.2f} / {np.median(t[t > .01]):.1f}, {t.max():.0f} | {sum(q['failed'][a] for q in Q)} | {' / '.join(f'{v:+.2f}' for v in np.percentile(c, [5, 50, 95]))} |")
    for a in ARMS: print(a, *[f"\n  {s}: {W[s]['base']['eq'][:150]}  ->  {W[s][a]['eq'][:150]}; error {G[s]['base']['mse_in']:.4f} -> {G[s][a]['mse_in']:.4f}, right {int(G[s]['base']['right'])} -> {int(G[s][a]['right'])}" for s in W if W[s][a]["changed"]])
