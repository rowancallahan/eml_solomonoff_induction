"""Is a missing building block the cause?  Diagnosis only, not a change of the package: today's search, but the list of terms offered inside a function (infer.simple) also holds the blocks named here.   python laws_oracle.py BLOCK_DIR RUN_OUT MODE k/n
MODE own: exactly the blocks the true form needs (an oracle);   all: every u(x_i) * x_j and x_i * x_j / x_k of the inputs in use (what a real change could offer);   none: the list as it is."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, time, itertools, numpy as np, model as M, infer
x = lambda j: ("x", j - 1); NEED = {850125: [("mul", ("sin", x(1)), x(1))], 850129: [("mul", ("exp", x(2)), x(1))], 850140: [("div", ("mul", ("ln", x(1)), x(2)), x(3))], 850210: [("mul", ("exp", ("sc", x(1), 1 / 2.48)), x(1))], 850283: [("div", ("mul", x(2), x(3)), x(1))], 850090: [], 850068: [], 850057: [], 850015: [], 850067: []}
def every(vs): X = [("x", j) for j in vs]; return [("mul", (u, a), b) for u in M.U if u != "neg" for a in X for b in X] + [("div", ("mul", a, b), c) for a, b in itertools.combinations(X, 2) for c in X if c not in (a, b)]
if __name__ == "__main__":
    B, OUT, MODE = sys.argv[1:4]; k, n = map(int, sys.argv[4].split("/")); z = np.load(B + "/block.npz"); P = {q["seed"]: q for q in json.load(open(OUT + "/../truth_scores.json"))}; old = infer.simple; size = []
    def simple(X, vs, N, P_, single=False, extra=()):
        r = old(X, vs, N, P_, single, extra if single else tuple(extra) + tuple(NEED[s] if MODE == "own" else every(vs) if MODE == "all" else ())); size.append(len(r[0])); return r
    infer.simple = simple; W = [s for s in NEED if NEED[s]] if MODE == "own" else list(NEED)
    for s in W[k::n]:
        X, y = z[f"{s}_X"], z[f"{s}_y"]; t = time.time(); m, _ = infer.fast(X, y, P[s]["noise"], seed=0, budget=110, max_gb=3); b = max(m.finite(), key=lambda q: q.lp); tr = eval(P[s]["trees"]); l = m.fit(0, tr, np.array(P[s]["v"][1 + len(tr):]))[0] + m.lprior(0, tr); r = [q for q in m.finite() if q.lp > l - 3]; print(json.dumps(dict(seed=s, mode=MODE, secs=round(time.time() - t), best_minus_truth=round(b.lp - l, 1), today=round(-P[s]["lead"], 1), list=max(size), best=("exp: " * b.top + " + ".join(map(M.show, b.trees)))[:220])), flush=True)
