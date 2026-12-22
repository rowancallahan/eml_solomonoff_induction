"""Numeric overlap check.  usage: python overlap.py ref K/N | own K/N > out.jsonl   (shards)
A form f (constants drawn, inputs in its box) overlaps a reference g if some choice of g's constants, input scales, a and b gives a + b g = f to 1e-6 max error.
Every number in g is freed (integer exponents stay); inputs of g beyond those of f are frozen to free constants (every assignment up to symmetry)."""
import ast, sys, json, itertools, subprocess, re, zlib, numpy as np
from scipy.optimize import least_squares
import scipy.special as ss
from forms import F
np.seterr(all="ignore"); R = "/".join(__file__.split("/")[:-1]) + "/.." if "/" in __file__ else ".."
NS = {k: getattr(np, k) for k in "sin cos tan tanh cosh sinh exp log log10 sqrt arctan arcsin arccos where minimum maximum abs pi".split()} | {k: getattr(ss, k) for k in ("erfc", "j1", "exp1", "ndtr")} | dict(ln=np.log, cot=lambda x: 1 / np.tan(x))
class Free(ast.NodeTransformer):  # numbers -> _k[i], integer exponents and subscripts kept
    def __init__(s): s.k = []
    def visit_Constant(s, n): s.k.append(float(n.value)); return ast.parse(f"_k[{len(s.k) - 1}]", mode="eval").body
    def visit_Name(s, n): return s.visit_Constant(ast.Constant(s.names[n.id])) if n.id in s.names else n
    def visit_Subscript(s, n): return n
    def visit_BinOp(s, n):
        e = n.right.operand if isinstance(n.right, ast.UnaryOp) else n.right; keep = isinstance(n.op, ast.Pow) and isinstance(e, ast.Constant) and float(e.value).is_integer()
        n.left = s.visit(n.left); n.right = n.right if keep else s.visit(n.right); return n
def freed(expr, args, names={}, ns={}):  # -> (g(columns, constants), start constants)
    t = Free(); t.names = names; e = ast.unparse(t.visit(ast.parse(expr.strip(), mode="eval").body)); return eval(f"lambda _k, {', '.join(args)}: {e}", NS | ns), t.k
def refs():
    out = {}; src = lambda f: ast.parse(open(f"{R}/{f}").read())
    dic = lambda m, v: next(n.value for n in m.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == v for t in n.targets))
    al = dict(s=np.sin, e=np.exp, l=np.log, q=np.sqrt, np=np)
    for f, v, G in (("bench_classic.py", "T", dict(G=6.674, PI=np.pi)), ("new_forms.py", "NEW", {})):
        d = dic(src(f), v)
        for k, x in zip(d.keys, d.values):
            la = next(n for n in x.elts if isinstance(n, ast.Lambda)); a = [q.arg for q in la.args.args]; out[f"{f[:-3]}:{k.value}"] = (*freed(ast.unparse(la.body), a, G, al), len(a))
    d = dic(src("bench_wide.py"), "T")
    for k, x in zip(d.keys, d.values):
        b = re.sub(r"X\[:, (\d)\]", r"x\1", ast.unparse(x.elts[0].body)); p = 1 + max(int(c) for c in re.findall(r"x(\d)", b)); out[f"wide:{k.value}"] = (*freed(b, [f"x{j}" for j in range(p)], {}, al), p)
    git = lambda r: subprocess.run(["git", "-C", R, "show", r], capture_output=True, text=True, check=True).stdout
    for d in json.loads(git("origin/holdout:data/holdout/manifest.json"))["datasets"]:
        if d["kind"] == "equation": p = len(d["ranges"]); out["frozen:" + d["name"]] = (*freed(d["truth"], [f"x{j}" for j in range(p)], dict(pi=np.pi)), p)
    for n, (e, v) in json.load(open(f"{R}/holdout_next/srbench_eqs.json")).items():
        v = [q.strip('"') for q in v]; m = {q: f"v{j}" for j, q in enumerate(v)}; e = re.sub(r"[A-Za-z_]\w*", lambda q: m.get(q[0], q[0]), e); out["srb:" + n] = (*freed(e, list(m.values()), dict(pi=np.pi)), len(v))
    ng = {1: "x0**3+x0**2+x0", 2: "x0**4+x0**3+x0**2+x0", 3: "x0**5+x0**4+x0**3+x0**2+x0", 4: "x0**6+x0**5+x0**4+x0**3+x0**2+x0", 5: "sin(x0**2)*cos(x0)-1", 6: "sin(x0)+sin(x0+x0**2)", 7: "log(x0+1)+log(x0**2+1)", 8: "sqrt(x0)",
          9: "sin(x0)+sin(x1**2)", 10: "2*sin(x0)*cos(x1)", 11: "x0**x1", 12: "x0**4-x0**3+x1**2/2-x1", 13: "2.5*cos(x0)+x1**2",  # 13: PySR README toy; 14-: single odd terms of bench_rand.py and ODE right-hand sides of notes/paper_benchmarks.md
          14: "x0*x1", 15: "x0/x1", 16: "x0**1.5", 17: "x0**1.5*x1**2.5", 18: "x0**1.5*x1**2.5*x2**.5", 19: "x0*(28-x1)-x2", 20: "x0*x1-2.7*x2", 21: ".25*x0*x1-x1", 22: ".2+x1*(x0-5.7)", 23: "x0**1.5*x1**2.5*x2**.5*x3**.7"}
    for k, e in ng.items(): p = 1 + max(int(c) for c in re.findall(r"x(\d)", e)); out[f"extra:{k} {e}"] = (*freed(e, [f"x{j}" for j in range(p)]), p)
    return out
def mine(n):  # freed constants are the k's only; numbers of the law stay
    s, box, K, *_ = F[n]; f = eval(f"lambda _k, {', '.join(f'x{j}' for j in range(len(box)))}: " + re.sub(r"\bk(\d)", r"_k[\1]", s), NS); return f, [float(np.sqrt(a * b)) for a, b in K], len(box)
def sample(n, rng, N=60):
    s, box, K, *_ = F[n]; f, _, p = mine(n); k = [np.exp(rng.uniform(np.log(a), np.log(b))) for a, b in K]; X = np.stack([rng.uniform(b[0], b[1], N) for b in box]); y = np.broadcast_to(f(k, *X), N).astype(float); assert np.isfinite(y).all(), n; return X, y
def fit(g, k0, X, y, maps, pr, rng, starts=2):  # smallest max error of a + b g over constants, scales and assignments
    h = np.abs(X).max(1); U = X / h[:, None]; yc = (y - y.mean()) / np.abs(y - y.mean()).max(); q, m = len(k0), pr; best = np.inf; k0 = np.array(k0)
    for mp in maps:
        def res(t, full=False):
            Z = [t[q + j] * (U[mp[j]] if mp[j] >= 0 else 1.) for j in range(m)]; v = np.broadcast_to(np.asarray(g(t, *Z), float), yc.shape)
            if not np.isfinite(v).all() or np.ptp(v) < 1e-12 * np.abs(v).max() + 1e-300: return np.full(len(yc), 9.)
            v = v - v.mean(); r = yc - v * (v @ yc) / (v @ v); return r if np.isfinite(r).all() else np.full(len(yc), 9.)
        for s in range(starts * 12):
            big = s >= starts; t0 = np.r_[k0 * np.exp(rng.normal(0, 1.5 if s else 0, q)), np.exp(rng.normal(.5, 1, m) if s else np.full(m, .7))]; t0[q:] *= rng.choice([1, 1, 1, -1], m) if s else 1
            if big and not best_m < 3e-2: break
            if s == 0: best_m = np.inf
            if q + m > len(yc) or res(t0)[0] == 9.: continue
            r = least_squares(res, t0, method="lm", max_nfev=(150 if big else 25) * (q + m)); e = np.abs(r.fun).max(); best_m = min(best_m, e)
            if best_m < 1e-6: return best_m
        best = min(best, best_m)
    return best
def symm(g, k0, p, rng):  # classes of inputs that can be exchanged
    Z = rng.uniform(.2, .8, (p, 9)); v = g(k0, *Z); c = list(range(p))
    for i in range(p):
        for j in range(i): W = Z.copy(); W[[i, j]] = W[[j, i]]; c[i] = c[j] if np.allclose(g(k0, *W), v, rtol=1e-9, equal_nan=False) and c[i] == i else c[i]
    return c
def monomial(g, k0, p):  # a + b * monomial is covered by the free-exponent entries of refs()
    U = np.random.default_rng(1).uniform(.2, .8, (p, 60)); v = np.abs(np.broadcast_to(g(k0, *U), 60)); A = np.c_[np.ones(60), np.log(U.T)]; return np.isfinite(v).all() and np.abs(A @ np.linalg.lstsq(A, np.log(v), rcond=None)[0] - np.log(v)).max() < 1e-9
def maps(p, pr, cl, cap=130):
    out, seen = [], set()
    for sl in itertools.permutations(range(pr), p):
        m = [-1] * pr; [m.__setitem__(s, j) for j, s in enumerate(sl)]; key = tuple(tuple(sorted(m[i] for i in range(pr) if cl[i] == c)) for c in sorted(set(cl)))
        if key not in seen: seen.add(key); out.append(m)
    return out[:cap]
if __name__ == "__main__":
    what, sh = sys.argv[1], [int(a) for a in sys.argv[2].split("/")]; G = refs() if what == "ref" else {n: mine(n) for n in F}
    jobs = [(n, r) for n in F for r in G if n != r and G[r][2] >= len(F[n][1])]; jobs = [j for j in jobs if zlib.crc32(repr(j).encode()) % sh[1] == sh[0]]
    if len(sys.argv) > 4: keep = set(json.load(open(sys.argv[4]))); jobs = [j for j in jobs if j[0] in keep and (what == "ref" or j[1] in keep)]
    if len(sys.argv) > 3: jobs = [j for j in jobs if (G[j[1]][2] == len(F[j[0]][1])) == (sys.argv[3] == "same")]
    mono = {r for r, (g, k0, p) in G.items() if what == "ref" and monomial(g, k0, p)}; jobs = [j for j in jobs if j[1] not in mono or G[j[1]][2] == len(F[j[0]][1])]
    print(len(jobs), "pairs", file=sys.stderr)
    for n, r in jobs:
        rng = np.random.default_rng(zlib.crc32((n + r).encode())); g, k0, pr = G[r]; X, y = sample(n, rng, 40); e = fit(g, k0, X, y, maps(len(X), pr, symm(g, k0, pr, rng)), pr, rng)
        if e < 1e-2: print(json.dumps([n, r, float(f"{e:.2g}"), pr - len(X)]), flush=True)
    print(json.dumps(["done", what, sh]), flush=True)
