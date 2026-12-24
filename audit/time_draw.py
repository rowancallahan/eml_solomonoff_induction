"""Draws the closed block for the test of the time patch.  Prints counts and hashes, never a law.   usage (in the grid-linear checkout): time_draw.py run DIR | save DIR
seeds   of 870,800-871,099 the 140 lowest with 3-4 inputs and the 60 lowest with 1-2 inputs, the mix of the repair's test at 1,800 rows; the number of inputs is the first random number of a seed, so nothing is drawn to choose
laws    new_laws.draw, unchanged; in seed order no law whose form came before, here or in 850,000-850,359 and 870,000-870,359 (method: sine_redraw.py)
rows    law, slope and noise sd of the draw; 1,800 rows, 2,000 + 2,000 test points from rng [seed, SALT, 1800], as diag/start_data.py; the version with 300 rows is the first 300 of them
save    X and y to data_new_laws/time200.npz with hashes; truths and test points stay in DIR until all rows of the test are in"""
import os, sys, json, time, pickle, hashlib, multiprocessing, numpy as np, sympy as sp; H = os.path.dirname(os.path.abspath(__file__)); sys.path.append(H)
import new_laws as NL, sine_redraw as SR
ALL, N = range(870_800, 871_100), 1800; p = {s: int(np.random.default_rng([s, NL.SALT]).integers(1, 5)) for s in ALL}; PICK = sorted([s for s in ALL if p[s] >= 3][:140] + [s for s in ALL if p[s] <= 2][:60]); assert len(PICK) == 200; NL.DEBUG = ALL
OLD = {t["key"] for f in ("block", "dev870", "laws240") for t in json.load(open(f"{H}/../data_new_laws/{f}_truths.json"))}
def before(K, s): return OLD | {K[r] for r in PICK if r < s and r in K}
def run(d):
    f = d + "/laws.pkl"; D = pickle.load(open(f, "rb")) if os.path.exists(f) else {}; key = lambda: {s: q["meta"]["key"] for s, q in D.items()}
    while bad := [s for s in PICK if s not in D or key()[s] in before(key(), s)]:
        print(time.strftime("%H:%M"), len(bad), "to draw", flush=True); K = key()
        with multiprocessing.Pool(4) as P:
            for s, q in P.imap_unordered(SR.fast, [(s, before(K, s)) for s in bad], chunksize=1): D[s] = q; pickle.dump(D, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
    print(time.strftime("%H:%M"), "done", len(D), flush=True)
def rows(q):
    m = q["meta"]; s, n = m["seed"], m["p"]; g = sp.lambdify(sp.symbols(f"x1:{n + 1}", positive=True), NL.sym(q["truth"]), "numpy"); assert n == p[s] and .8 < np.std(q["y"] - g(*q["X"].T)) / m["sd"] < 1.2
    rng = np.random.default_rng([s, NL.SALT, N]); X, Xt, Xe = (rng.uniform(a, b, (k, n)) for a, b, k in ((NL.LO, NL.HI, N), (NL.LO, NL.HI, 2000), (NL.HI, NL.HE, 2000))); r = dict(X=X, y=g(*X.T) + m["sd"] * rng.standard_normal(N), Xt=Xt, ft=g(*Xt.T), Xe=Xe, fe=g(*Xe.T)); assert all(np.isfinite(v).all() for v in r.values()); return r
def save(d):
    D = pickle.load(open(d + "/laws.pkl", "rb")); assert sorted(D) == PICK; K = [D[s]["meta"]["key"] for s in PICK]; assert len(set(K)) == 200 and not OLD & set(K); R = {s: rows(D[s]) for s in PICK}; T = [D[s]["meta"] | dict(truth=D[s]["truth"], sha256=NL.digest(R[s] | dict(truth=D[s]["truth"]))) for s in PICK]
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); h = lambda X, y: hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest(); o = f"{H}/../data_new_laws/time200"
    np.savez_compressed(d + "/time200_full.npz", **{f"{s}_{k}": v for s in PICK for k, v in R[s].items()}); json.dump(T, open(d + "/time200_truths.json", "w")); np.savez_compressed(o + ".npz", **{f"{s}_{k}": R[s][k] for s in PICK for k in "Xy"})
    json.dump(dict(file=sha(o + ".npz"), full_file=sha(d + "/time200_full.npz"), truths_file=sha(d + "/time200_truths.json"), sets={s: h(R[s]["X"], R[s]["y"]) for s in PICK}, first300={s: h(R[s]["X"][:300], R[s]["y"][:300]) for s in PICK}), open(o + "_sha256.json", "w"), indent=1); print("200 laws, seeds", PICK[0], "-", PICK[-1], "file", sha(o + ".npz")[:16], "truths", sha(d + "/time200_truths.json")[:16])
if __name__ == "__main__": dict(run=run, save=save)[sys.argv[1]](sys.argv[2])
