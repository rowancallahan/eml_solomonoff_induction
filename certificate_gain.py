"""Does the step of certificate.py bring the equation nearer to the truth?  For every set with a gain: steps until none gains, then the intercept test; before and after as rows for step2_grade.py.
python certificate_gain.py OPEN RULES ROWS.jsonl CERT*.jsonl"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, time, pickle, numpy as np, infer, model as M; from certificate import best_step
def _text():  # the converter of step2_report.py: equation -> sympy text
    import textwrap; s = open(os.path.dirname(os.path.abspath(__file__)) + "/step2_report.py").read(); d = {}; exec("import sympy as sp\n" + textwrap.dedent(s[s.index("    def sym("):s.index("    out = []")]), d); return d["text"]
if __name__ == "__main__":
    OPEN, RULES, OUT = sys.argv[1:4]; Q = [q for f in sys.argv[4:] for q in map(json.loads, open(f))]; assert len(Q) == 560; Z = {int(q[:-2]): f for f in glob.glob(OPEN + "/*.npz") for q in np.load(f).files if q.endswith("_X")}; o = open(OUT, "w"); text = _text()
    for q in sorted((q for q in Q if q["gain"] > 0), key=lambda q: q["seed"]):
        s = q["seed"]; z = np.load(Z[s]); R = pickle.load(open(f"{RULES}/{s}.pkl", "rb")); w = max(R, key=lambda n: R[n]["logZ"]); m = infer.Model(z[f"{s}_X"], z[f"{s}_y"], w); assert w == "normal"; a = st = M.State(*R[w]["st0"]); n, t = 0, time.time()
        while (b := best_step(m, st))[1] > 1e-9: st = b[0]; n += 1; assert n < 50
        A, B = set(a.trees), set(st.trees); print(s, "steps", n, "gain %.2f" % (st.lp - a.lp), "secs %.1f" % (time.time() - t), "out", [M.show(e) for e in A - B], "in", [M.show(e) for e in B - A], flush=True)
        for arm, e in (("before", a), ("after", st)): q_ = m.icept(e); print(json.dumps(dict(seed=s, arm=arm, secs=1., status="ok", expr=text(q_.top, q_.trees, q_.v))), file=o, flush=True)
