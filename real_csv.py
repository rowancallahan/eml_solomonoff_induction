"""Every run on the real development sets in one file. usage: python real_csv.py -> results/real_runs.csv (after every new batch of runs; results/real_{cv,new,more}/*.jsonl)
set, data (measured / simulated), batch (older / added), wide, tag, by_object, N, p (rows and inputs of the set), fold, method, pick (the declared version of a method: 1), status, mse, mae (raw units of y, held-out rows), rel_mse (/ that of the training mean), rel_mae (/ that of the training median), size (tokens, real_more_report.py), noise, equation.
ours_normal_noise: only the folds of real_normal.py (139, added sets, constants printed as c) and real_normal_old.py (84, older sets). A run without a finite prediction has empty errors; tables count it as the training mean. Inputs in equations: x1, x2, .. = the columns that are not constant in the training rows of that fold, in the order of the cleaned set. Our equations are evaluated again and must give the stored predictions."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from fractions import Fraction
import sys, re, csv, json, glob, collections, numpy as np; from multiprocessing import get_context
from real_table import SIM, PARTS; from real_more_report import length, own
PICK = {"ours", "more_evidence", "operon_mdl", "pysr_pick", "tabpfn", "gbm", "ridge", "lasso", "linear", "susier_all", "boom_all"}
bi = lambda s: lambda a, b: f"({a} {s} {b})"; un = lambda n: lambda a: f"{n}({a})"
TXT = dict(add=bi("+"), sub=bi("-"), mul=bi("*"), div=bi("/"), sq=lambda a: f"{a}**2" if re.fullmatch(r"\w+", a) else f"({a})**2", cube=lambda a: f"{a}**3" if re.fullmatch(r"\w+", a) else f"({a})**3", inv=lambda a: f"(1 / {a})", neg=lambda a: f"(-{a})", eml=lambda a, b: f"(exp({a}) - log({b}))") | {k: un(v) for k, v in dict(sqrt="sqrt", exp="exp", ln="log", sin="sin", cos="cos").items()}
class T(str):  # text that grows by the operations of the key
    def __mul__(s, b): return T(f"({s} * {b})")  # c*c*x
    def __add__(s, b): return T(f"({s} + {b})")
def ours(o, digits=10):  # key + constants -> text
    t, K, top = o["key"], o["K"], o["key"].startswith("exp: "); v = iter(o["v"][1 + K:]); g = lambda c: f"C({c:.{digits}g})"; t = re.sub(r"(?<![\w.])-?\d+(?:/\d+)?(?=\*| \+ )", lambda q: f"C({float(Fraction(q[0]))!r})", t[5:] if top else t); t = re.sub(r"\bc\b", lambda _: g(next(v)), t); assert next(v, None) is None
    d, L = 0, [""]
    for c in t: d += (c == "(") - (c == ")"); L = L + [""] if c == "+" and d == 0 else L[:-1] + [L[-1] + c]
    class C(float):
        def __mul__(s, b): return T(f"({float(s):.{digits}g} * {b})")
        def __add__(s, b): return T(f"({float(s):.{digits}g} + {b})")
    env = {k: (lambda *a, f=f: T(f(*a))) for k, f in TXT.items()} | {f"x{j}": T(f"x{j}") for j in map(int, set(re.findall(r"\bx(\d+)", t)))} | dict(C=C)
    r = [f"{b:.{digits}g} * {eval(q, env)}" for b, q in zip(o["v"][1:], L)] if K else []; s = " + ".join([f"{o['v'][0]:.{digits}g}"] * (o["v"][0] != 0 or not K) + r); return f"exp({s})" if top else s
def value(s, Z): e = {f"x{j + 1}": Z[:, j] for j in range(Z.shape[1])} | {k: getattr(np, k) for k in ("exp", "log", "sin", "cos", "sqrt")}; return np.broadcast_to(np.asarray(eval(s, e), float), len(Z))
def job(a):
    n, new, R = a; np.seterr(all="ignore"); os.environ.pop("MORE", None); os.environ |= dict(MORE="1") if new == 2 else {}; D = __import__("real_new" if new else "real_cv"); from dense_check import dense; out, off = [], 0; N, p = D.data(n)[0].shape
    for f in range(5):
        X, y, Z, z = D.split(n, f"f{f}"); b2, b1 = ((z - y.mean()) ** 2).mean(), np.abs(z - np.median(y)).mean()
        def add(m, q, r, eq="", size="", noise=""):
            ok = q is not None and np.isfinite(q).all(); e2, e1 = (((q - z) ** 2).mean(), np.abs(q - z).mean()) if ok else ("", ""); out.append(dict(set=n, batch="added" if new == 2 else "older", N=N, p=p, fold=f, method=m, pick=int(m in PICK), status=r["status"] if ok or r["status"] != "ok" else "not finite", mse=e2 and f"{e2:.8g}", mae=e1 and f"{e1:.8g}", rel_mse=e2 and f"{e2 / b2:.6g}", rel_mae=e1 and f"{e1 / b1:.6g}", size=size, noise=noise, equation=eq))
        for r in R:
            if r["split"] != f"f{f}": continue
            if r["status"] != "ok": [add(m, None, r) for m in PARTS.get(r["method"], (r["method"],))]; continue
            for m in PARTS.get(r["method"], (r["method"],)):
                o = r["out"][m]; q = np.array(o["pred"], float); eq = o.get("eq", ""); m = "ours_normal_noise" if m == "normal" else m; eq, o = (ours(o) if "v" in o else o["key"], o | dict(noise="normal")) if m == "ours_normal_noise" else (eq, o)
                if m == "ours": eq = ours(o); w = value(ours(o, 17), Z); g = np.isfinite(q); assert np.allclose(w[g], q[g], rtol=1e-6, atol=1e-6 * max(y.std(), 1e-300)), (n, f, eq); lev, h = dense(X, y, Z); win = lev > o["lp"]
                add(m, q, r, eq, own(o) if m == "ours_normal_noise" else length(eq.replace("**2", " ^ 2")) if eq else o.get("size", ""), o.get("noise", ""))
                if m == "ours": add("more_evidence", h if win else q, r, "" if win else eq, "" if win else out[-1]["size"], "normal" if win else o["noise"])
    return out
if __name__ == "__main__":
    import real_more_data as Q; G = []
    for d, new in (("real_cv", 0), ("real_new", 1), ("real_more", 2)):
        H = collections.defaultdict(dict); first = ("grid-mae-b", "trig-pysr-b", "trig-operon-b"); fs = sorted(glob.glob(f"results/{d}/*.jsonl") + ([f for f in glob.glob("results/real_normal/*.jsonl") if "/old-" not in f] if new == 2 else []), key=lambda f: (first.index(b) if (b := os.path.basename(f)[:-6]) in first else -1, f))
        [H[r["dataset"]].setdefault((r["split"], r["method"]), r) for f in fs for r in map(json.loads, open(f)) if r["split"][0] == "f"]; [H[r["dataset"]].__setitem__((r["split"], "normal"), r | dict(method="normal")) for f in glob.glob("results/real_normal/old-*.jsonl") for r in map(json.loads, open(f)) if new < 2 and r["dataset"] in H]; G += [(n, new, list(v.values())) for n, v in H.items()]
    with get_context("spawn").Pool(int(os.environ.get("NPROC", 1)), maxtasksperchild=1) as P: E = [r for L in P.imap(job, G, chunksize=1) for r in L]
    tag = {r["set"]: r for f in ("", "_more") for r in json.load(open(f"results/real_tags{f}.json"))}; H = "set data batch wide tag by_object N p fold method pick status mse mae rel_mse rel_mae size noise equation".split(); E.sort(key=lambda r: (r["batch"] != "older", r["set"], r["method"], r["fold"]))
    with open("results/real_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, H); w.writeheader(); [w.writerow(r | dict(data="simulated" if r["set"] in SIM else "measured", wide=int(tag[r["set"]]["wide"]), tag=tag[r["set"]]["tag"], by_object=int(bool(Q.MORE.get(r["set"], {}).get("objects"))))) for r in E]
    print(len(E), "rows", len({r["set"] for r in E}), "sets", collections.Counter(r["status"] for r in E), collections.Counter(r["method"] for r in E))
