"""Family "sparse linear, some with mild terms".  Definition, reasons, grade: notes/family_plan.md.  Written without opening our prior, search or proposals.
y = c + sum of linear terms b x_j + sum of mild terms b m(x) + noise; nothing nested.  usage: family.py examples | stats | save TEST_FILE (needs FROZEN=hash of the frozen version)
draw(seed) -> X, y, Xt, ft (same distribution), Xe, fe (extrapolation), truth (text, inputs x1..), meta.  Every draw stands alone: any subset of seeds can be drawn."""
import os, sys, json, hashlib, collections, numpy as np
DEV, TEST, SALT = range(810_000, 812_200), range(820_000, 820_360), 20261223
CELL = "LM" * 9 + "LN"  # by seed mod 20: 10 L = linear only, 9 M = linear + 1-3 mild terms, 1 N = 1-3 mild terms only
KINDS, SHARE = ("inter", "square", "cube", "ratio", "log", "sin", "cos"), (.35, .15, .05, .15, .15, .075, .075)
F = dict(inter=lambda a, b, w: a * b, square=lambda a, w: a ** 2, cube=lambda a, w: a ** 3, ratio=lambda a, b, w: a / b, log=lambda a, w: np.log(a), sin=lambda a, w: np.sin(w * a), cos=lambda a, w: np.cos(w * a), lin=lambda a, w: a)
TXT = dict(inter="x{}*x{}", square="x{}**2", cube="x{}**3", ratio="x{}/x{}", log="log(x{})", sin="sin({w!r}*x{})", cos="cos({w!r}*x{})", lin="x{}")
def value(t, X): return F[t["kind"]](*[X[:, j] for j in t["inputs"]], t["w"])
def inputs(rng, n, p, rho, positive, wide):  # AR(1) between neighbouring columns; wide = the extrapolation range
    Z = rng.standard_normal((n, p))
    for j in range(1, p) if rho else (): Z[:, j] = rho * Z[:, j - 1] + np.sqrt(1 - rho ** 2) * Z[:, j]
    if not positive: return Z * (1.5 if wide else 1)
    from scipy.special import ndtr; U = ndtr(Z); return 5 + 2.5 * U if wide else .5 + 4.5 * U
def draw(seed):
    assert seed in DEV or seed in TEST and os.environ.get("FROZEN"), "test seeds are sealed until a version is frozen"; rng = np.random.default_rng([seed, SALT]); cell = CELL[seed % 20]
    k = 0 if cell == "N" else int(rng.integers(10, 41)) if rng.random() < (1 / 3 if cell == "L" else 1 / 6) else int(rng.integers(1, 9)); m = 0 if cell == "L" else int(rng.integers(1, 4))
    loguni = lambda a, b: int(round(np.exp(rng.uniform(np.log(a), np.log(b))))); p = loguni(max(5, 2 * k), 1000); N = loguni(max(50, 4 * k), 500); positive = bool(rng.random() < .5); rho = float(rng.choice([0, 0, .5, .8])); noise = float(rng.choice([.1, .3, 1.]))
    X, Xt, Xe = (inputs(rng, n, p, rho, positive, w) for n, w in ((N, False), (2000, False), (2000, True))); S = [int(j) for j in rng.choice(p, k, replace=False)]; T = [dict(kind="lin", inputs=[j], w=None) for j in S]
    ok = [q for q in KINDS if positive or q not in ("log", "ratio")]; sh = np.array([SHARE[KINDS.index(q)] for q in ok]); sh /= sh.sum(); have = set()
    while len(T) < k + m:
        kind = str(rng.choice(ok, p=sh)); a = 2 if kind in ("inter", "ratio") else 1; J = []
        while len(J) < a:
            j = int(rng.choice(S)) if S and rng.random() < .5 else int(rng.integers(p))  # half of the inputs of mild terms are inputs that also act linearly
            if j not in J: J.append(j)
        J = sorted(J) if kind == "inter" else J
        if (kind, *J) not in have: have.add((kind, *J)); T.append(dict(kind=kind, inputs=J, w=float(f"{rng.uniform(1, 3):.3g}") if kind in ("sin", "cos") else None))
    for t in T: e = float(np.exp(rng.uniform(np.log(.1), 0)) * rng.choice([-1, 1])); t["b"] = float(f"{e / value(t, Xt).std():.4g}"); t["effect"] = round(e, 3)  # effect = sd of the term's contribution
    g = lambda Z: sum(t["b"] * value(t, Z) for t in T); sd_f = float(g(Xt).std()); c = 0. if rng.random() < .25 else float(f"{rng.uniform(-2, 2) * sd_f:.4g}"); sd = noise * sd_f
    f = c + g(X); A = np.column_stack([np.ones(N)] + [value(t, X) for t in T]); se = sd * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))[1:]
    for t, s in zip(T, se): M = p * (p - 1) / 2 if len(t["inputs"]) == 2 else p; t["t"] = round(abs(t["b"]) / float(s), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(M)) + 2)
    truth = " + ".join([repr(c)] * (c != 0) + [f"{t['b']!r}*" + (TXT[t["kind"]].format(*[j + 1 for j in t["inputs"]], w=t["w"]) if t["kind"] != "ratio" else "x{}/x{}".format(*[j + 1 for j in t["inputs"]])) for t in T])
    D = dict(X=X, y=f + sd * rng.standard_normal(N), Xt=Xt, ft=c + g(Xt), Xe=Xe, fe=c + g(Xe), truth=truth, meta=dict(seed=seed, cell=cell, p=p, N=N, k=k, m=m, positive=positive, rho=rho, noise=noise, sd=sd, c=c, terms=T)); assert all(np.isfinite(D[q]).all() for q in ("X", "y", "Xt", "ft", "Xe", "fe")); return D
def digest(D): return hashlib.sha256(b"".join(np.ascontiguousarray(D[k]).tobytes() for k in ("X", "y", "Xt", "ft", "Xe", "fe")) + D["truth"].encode()).hexdigest()
def test():
    D = draw(810_003); E = draw(810_003); assert digest(D) == digest(E); env = {f"x{j + 1}": D["Xt"][:, j] for j in range(D["meta"]["p"])} | dict(sin=np.sin, cos=np.cos, log=np.log)
    for s in range(810_000, 810_040): D = draw(s); env = {f"x{j + 1}": D["Xe"][:, j] for j in range(D["meta"]["p"])} | dict(sin=np.sin, cos=np.cos, log=np.log); assert np.allclose(eval(D["truth"], {"__builtins__": {}}, env), D["fe"], rtol=1e-9, atol=1e-9 * D["ft"].std())
    try: draw(820_000)
    except AssertionError: return
    raise SystemExit("test seeds are not sealed")
if __name__ == "__main__":
    test(); c = sys.argv[1]
    if c == "examples":
        for s in map(int, sys.argv[2:]): D = draw(s); M = D["meta"]; print(f"{s} {M['cell']} p={M['p']} N={M['N']} rho={M['rho']} noise={M['noise']} {'U(.5,5)' if M['positive'] else 'N(0,1)'} seen {sum(t['seen'] for t in M['terms'])}/{len(M['terms'])}: {D['truth']}")
    if c == "stats":
        M = [draw(s)["meta"] for s in range(810_000, 810_360)]; C = collections.Counter; T = [t for m in M for t in m["terms"]]; print("cells", C(m["cell"] for m in M), "| linear terms > 8:", sum(m["k"] > 8 for m in M), "| N < p:", sum(m["N"] < m["p"] for m in M), "| rho", C(m["rho"] for m in M), "| noise", C(m["noise"] for m in M), "| positive", sum(m["positive"] for m in M)); print("p", np.percentile([m["p"] for m in M], [0, 25, 50, 75, 100]), "N", np.percentile([m["N"] for m in M], [0, 25, 50, 75, 100]))
        print("terms", C(t["kind"] for t in T), "seen: linear %.2f mild %.2f" % tuple(np.mean([t["seen"] for t in T if (t["kind"] == "lin") == q]) for q in (True, False))); print("all terms seen:", {q: f"{sum(all(t['seen'] for t in m['terms']) for m in M if m['cell'] == q)}/{sum(m['cell'] == q for m in M)}" for q in "LMN"}, "| none seen:", sum(not any(t["seen"] for t in m["terms"]) for m in M))
    if c == "save": B = [draw(s) for s in TEST]; np.savez_compressed(sys.argv[2], **{f"{D['meta']['seed']}_{k}": D[k] for D in B for k in ("X", "y", "Xt", "ft", "Xe", "fe")}); json.dump([dict(D["meta"], truth=D["truth"], sha256=digest(D)) for D in B], open(sys.argv[2] + "_truths.json", "w"))
