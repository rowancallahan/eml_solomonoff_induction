"""SISSO++: dimension by BIC or by 5-fold CV, with and without sin/cos, on fresh draws (seed 50, not in the grid). CV is run only where some dimension holds the truth (elsewhere the choice cannot matter).
usage: cd grid-linear checkout; REF=conda python; python audit_sisso_dim.py K/N"""
import os, sys, json, random, types, subprocess, tempfile; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import audit_cells as A, numpy as np, sympy as sp, bench_classic as BC, new_forms as NF; from rand_like import box_data, RMS
k, n = map(int, sys.argv[1].split("/")); L = list(BC.LVL); hit = lambda s: sorted({r["case"].split("|")[0] for r in A.show("grid-sisso-sindy-autofeat", f"grid_sissopp_{s}") if r["exact"]})  # laws SISSO++ can express: recovered at least once in the grid, + 4 with sin/cos
C = [(s, c, random.Random(s + c).choice(L)) for s, T in (("new_forms", hit("new_forms")), ("fair_term", hit("fair_term")), ("classic", ["sin x"]), ("new_forms", ["N03 cos x + offset", "N20 phase difference", "N38 rotation"])) for c in T]
def make(s, c, lv):
    if s == "classic": return *BC.data(c, lv, 50), lambda X: BC.f_of(c, X)
    if s == "new_forms": f = lambda X: NF.NEW[c][0](*X.T); return *box_data(f, NF.NEW[c][1], RMS(lv), seed=50), f
    f0, box = BC.T[c][1:]; lo, hi = np.array(box, float).T; Z = np.random.default_rng(12345).uniform(lo, hi, (20000, len(box))); f = lambda X: f0(*X.T) + f0(*Z.T).std() / Z[:, 0].std() * X[:, 0]; return *box_data(f, box, RMS(lv), seed=50), f
def ref(X, y, ops, mode): np.save("X.npy", X); np.save("y.npy", y); r = subprocess.run([os.environ["REF"], os.path.join(H, "sisso_dims.py"), "X.npy", "y.npy", ops, mode], capture_output=True, text=True); return json.loads(r.stdout.split("OUT ")[1]) if "OUT " in r.stdout else None
H = os.path.dirname(os.path.abspath(__file__))
for s, c, lv in C[k::n]:
    X, y, Xc, fc, f = make(s, c, lv)
    xs = sp.symbols(f"x1:{X.shape[1] + 1}", **({"positive": True} if min(X.min(), Xc.min()) > 0 else {"real": True})); os.chdir(tempfile.mkdtemp())
    for ops in ("plain", "trig"):
        D = ref(X, y, ops, "fit"); o = dict(suite=s, case=c, lvl=str(lv), ops=ops, crash=D is None)
        if D:
            J = [A.judge(sp.sympify(d["expr"], locals={v.name: v for v in xs}), xs, X, y, f(X), Xc, fc) for d in D]; ok = [bool(j["match"] and not j["junk"] and j["near"]) for j in J]; o |= dict(strict=ok, lenient=[j["match"] for j in J], bic=int(np.argmin([d["bic"] for d in D])) + 1)
            if any(o["lenient"]):
                V = ref(X, y, ops, "cv"); o["cv_crash"] = V is None
                if V: V = np.array(V); m = V.mean(0); i = int(m.argmin()); o |= dict(cv=i + 1, cv_1se=int(np.flatnonzero(m <= m[i] + V[:, i].std(ddof=1) / 5 ** .5)[0]) + 1, mse=m.tolist())
        print(json.dumps(o), flush=True)
