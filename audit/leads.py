"""Paired leads, our method against every complete rival -> results/audit_leads.jsonl.  Design fixed before the first run; NOT to be changed when columns arrive.
unit      the law (srbench: problem; random, linreg: the draw, each has its own truth; real data: the dataset), never the seed
right     wins / losses = cases that only our method / only the rival has right; exact two-sided sign-flip test on (wins - losses) per law; ahead / behind if p < 0.05
mse_in, mse_ex   min(relative squared error, 1), ours - rival, per case; mean over cases, 95% percentile bootstrap over laws (10,000, seed 0); ahead / behind if the interval excludes 0
otherwise level.  A row whose equation was cut or not stored is tried as the best and as the worst case; if the verdict depends on it: "unknown".
random:...  the same test on parts of the random suite (families; linear = sparse_lin + lin_odd; p >= 50, also by N).  Few draws each: p < 0.05 is hard to reach
v2 and v2_new count at 120 s only (later answers: wrong, error 1).  *_600 methods against *_600.  v2_new errors: its own runs, then the 31 reruns, then v2 rows (copied = how many).
usage: python leads.py   (after git fetch)"""
import json, os, subprocess, collections, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda f: [json.loads(l) for l in open(f"{H}/results/{f}.jsonl")]; G = lambda ref: [json.loads(l) for l in subprocess.run(["git", "-C", H, "show", ref], capture_output=True, text=True, check=True).stdout.splitlines()]
ALPHA, B = .05, 10_000; OURS = ("combined", "v2_new", "v2", "v2_600", "v2_new_600", "combined_600"); law = lambda s, c, k: (c, k) if s in ("random", "linreg") else c.split("|")[0]
def signflip(d):  # exact two-sided p of |sum of +-d_i|
    P = {0: 1.}
    for x in d:
        if x:
            Q = collections.defaultdict(float)
            for t, p in P.items(): Q[t + x] += p / 2; Q[t - x] += p / 2
            P = Q
    return float(min(1, sum(p for t, p in P.items() if abs(t) >= abs(sum(d)))))
def boot(D):  # D: law -> list of paired differences
    S = np.array([(sum(v), len(v)) for v in D.values()], float); i = np.random.default_rng(0).integers(0, len(S), (B, len(S))); m = S[i, 0].sum(1) / S[i, 1].sum(1); return float(S[:, 0].sum() / S[:, 1].sum()), *map(float, np.percentile(m, [2.5, 97.5]))
def merge(v): return v[0] if len(set(v)) == 1 else "unknown"
def right(a, b, s):  # a, b: case -> True / False / None (unknown)
    R = []
    for fill in ((True, False), (False, True)) if any(v is None for v in (*a.values(), *b.values())) else ((0, 0),):
        d = collections.Counter(); w = l = 0
        for k in a: x, y = (fill[0] if a[k] is None else a[k]), (fill[1] if b[k] is None else b[k]); w += x and not y; l += y and not x; d[law(s, *k)] += int(x) - int(y)
        p = signflip(list(d.values())); R.append((w, l, p, "level" if p >= ALPHA or w == l else "ahead" if w > l else "behind"))
    return dict(wins=R[-1][0], losses=R[-1][1], p=round(R[-1][2], 5), verdict=merge([r[3] for r in R]), laws=len(d))
def error(a, b, s):  # a, b: case -> capped error or None (unknown); less is better
    R = []
    for fill in ((0., 1.), (1., 0.)) if any(v is None for v in (*a.values(), *b.values())) else ((0, 0),):
        D = collections.defaultdict(list); [D[law(s, *k)].append((fill[0] if a[k] is None else a[k]) - (fill[1] if b[k] is None else b[k])) for k in a]; m, lo, hi = boot(D); R.append((m, lo, hi, "ahead" if hi < 0 else "behind" if lo > 0 else "level"))
    return dict(diff=round(R[-1][0], 6), lo=round(R[-1][1], 6), hi=round(R[-1][2], 6), verdict=merge([r[3] for r in R]), laws=len(D))
def test():
    assert signflip([1] * 6) == 2 / 64 and signflip([2, -2]) == 1 and signflip([]) == 1; k = [(str(i), 0) for i in range(8)]; T, F, N = (dict.fromkeys(k, v) for v in (True, False, None))
    assert right(T, F, "odd")["verdict"] == "ahead" and right(F, T, "odd")["verdict"] == "behind" and right(T, T, "odd")["verdict"] == "level" and right(T, N, "odd")["verdict"] == "unknown"; one = {q: q[0] == "0" for q in k}; assert right(one, F, "odd")["verdict"] == "level"
    assert error(dict.fromkeys(k, .1), dict.fromkeys(k, .2), "odd")["verdict"] == "ahead"
def main():
    test(); out = []; C = {(r["suite"], r["method"]): r for r in J("audit_cells")}; V = collections.defaultdict(dict)
    for r in J("audit_rows"): V[r["suite"], r["method"]][r["case"].split("|")[0] if r["suite"] == "random" else r["case"], r["seed"]] = r
    N = {s: len(V[s, "v2"]) for s, m in V if m == "v2"}; full = lambda s, m: len(V.get((s, m), ())) == N[s]
    ok = lambda r: bool(r["right"]) and (r["method"] not in ("v2", "v2_new", "combined") or r["secs"] <= 121)
    lost = lambda r: r["status"] == "lost" or r["status"] == "ok" and r["nearly"] is None and not r["right"]  # equation cut: right is not known
    info = lambda s, a, b: dict(setup=(C.get((s if s != "linreg" else "linreg_interaction", b)) or {}).get("setup"), setup_ours=(C.get((s if s != "linreg" else "linreg_interaction", a)) or {}).get("setup"))
    pairs = [(s, a, b) for s in N for a in OURS for q, b in list(V) if q == s and (b not in OURS or (a, b) == ("combined", "v2_new")) and full(s, a) and full(s, b) and a.endswith("_600") == ("_600" in b)]
    F = {k: (r["fam"], r["p"], r["N"]) for k, r in V["random", "v2"].items()}; P = {f"random:{f}": (lambda q, f=f: q[0] == f) for f in sorted({q[0] for q in F.values()})} | {"random:linear": lambda q: q[0] in ("sparse_lin", "lin_odd"), "random:p>=50": lambda q: q[1] >= 50} | {f"random:p>=50,N={n}": (lambda q, n=n: q[1] >= 50 and q[2] == n) for n in (50, 200, 1000)}
    def parts(s): return [(s, lambda k: True)] + [(g, lambda k, f=f: f(F[k])) for g, f in P.items()] * (s == "random")
    for s, a, b, g, in_ in [(*q, *x) for q in pairs for x in parts(q[0])]: A, Q = ({k: r for k, r in V[s, m].items() if in_(k)} for m in (a, b)); assert set(A) == set(Q); out.append(dict(suite=g, measure="right", method=a, rival=b, **right({k: ok(r) for k, r in A.items()}, {k: None if lost(r) and s != "linreg" else ok(r) for k, r in Q.items()}, s), n=len(A), copied=sum(bool(r.get("copied")) for r in A.values()), **info(s, a, b)))
    M = collections.defaultdict(dict); E = lambda r, c: None if r["status"] == "cut" else min(1., r["mse_" + c])
    for r in G("origin/grid-mae:results/grid_mae.jsonl"): M[r["suite"], r["method"]][r["case"], r["seed"]] = r
    late = lambda r: dict(r, mse_in=1., mse_ex=1.) if (r["secs"] or 0) > 121 else r
    for s in N:
        if (s, "v2") in M and not s.startswith("srbench"):
            v = {k: late(r) for k, r in M[s, "v2"].items()}; n = {k: late(r) for k, r in M.get((s, "v2new"), {}).items()}; x = {(r["case"], r["seed"]): dict(r, status="ok") for r in G("origin/speed:results/speed/anytime/noanswer31_ref120.jsonl") if r["suite"] == s}; M[s, "v2"] = v
            M[s, "v2_new"] = {k: dict(n.get(k) or x.get(k) or v[k], copied=k not in n and k not in x) for k in v}
    seen = subprocess.run(["git", "-C", H, "ls-tree", "--name-only", "origin/search-additive", "results/"], capture_output=True, text=True, check=True).stdout; one_ = lambda r: late(dict(r, mse_in=1. if r["mse_in"] is None else r["mse_in"], mse_ex=1. if r["mse_ex"] is None else r["mse_ex"], status="ok"))  # no answer or not finite: error 1
    for s in N:
        if s == "wide" or f"grid_combined_{s}.jsonl" in seen: M[s, "combined"] = {(r["case"], r["seed"]): one_(r) for r in G(f"origin/{dict(wide='noise').get(s, 'search-additive')}:results/grid_combined_{s}.jsonl") if "ModuleNotFoundError" not in r["status"]}
    for (s, b), Q in list(M.items()):
        if b in ("v2", "combined", "v2new", "v2_fbadc8b", "final1", "final1_ic") or b.endswith("_old") or s not in N or all(r["status"] in ("timeout", "fail") for r in Q.values()): continue
        for a in ("combined", "v2_new", "v2") if b != "v2_new" else ("combined",):
            A = M.get((s, a), {})
            if len(A) == len(Q) == N[s] and set(A) == set(Q) and not (a == "v2_new" and s == "linreg"):
                for c in ("in", "ex"):
                    for g, in_ in parts(s): x = [k for k in A if in_(k)]; out.append(dict(suite=g, measure="mse_" + c, method=a, rival=b, **error({k: E(A[k], c) for k in x}, {k: E(Q[k], c) for k in x}, s), n=len(x), copied=sum(bool(A[k].get("copied")) for k in x), **info(s, a, b)))
    R = collections.defaultdict(dict)
    for r in G("origin/grid-mae:results/grid_mae_real.jsonl"): assert (r["dataset"], 0) not in R[r["split"], r["budget"], r["method"]], r; R[r["split"], r["budget"], r["method"]][r["dataset"], 0] = min(1., r["score_mse"])
    for c in ("in", "ex"): R[next(q for q, *_ in R if q.startswith(c)), 120, "combined"] = {(r["case"], 0): min(1., one_(r)["mse_" + c]) for r in G("origin/search-additive:results/grid_combined_real.jsonl")}
    for (c, t, b), Q in list(R.items()):
        for a in ("combined", "v2new", "v2") if b != "v2new" else ("combined",):
            A = R.get((c, t, a), {})
            if b not in ("v2", "combined", "final1", "final1_ic") and len(A) == len(Q) == 28 and set(A) == set(Q): out.append(dict(suite=f"real_{t:.0f}s", measure="mse_" + c, method=a.replace("v2new", "v2_new"), rival=b, **error(A, Q, "real"), n=28, copied=0, setup=None, setup_ours=None))
    side = {(r["suite"], r["method"], r["measure"]): r for r in out if r["rival"] == "operon_default"}
    for r in out:  # "ahead of Operon" must hold against both picks, otherwise "level"
        if r["rival"] == "operon" and (d := side.get((r["suite"], r["method"], r["measure"]))): r["verdict_declared_pick"] = r["verdict"]; r["verdict"] = "level" if r["verdict"] == "ahead" and d["verdict"] != "ahead" else r["verdict"]
    for r in out: r["few_laws"] = r["laws"] < 10; r["tuned_on"] = r["method"] == "combined" and r["suite"] == "fair_term"; r["tuned_overlap"] = {"fair_term": "used for tuning", "classic": "all 40 laws", "wide": "10 of 18 laws", "new_forms": "2 of 40 laws"}.get(r["suite"]) if r["method"] == "combined" else None  # the factor screen was designed and selected on these 40 laws
    open(f"{H}/results/audit_leads.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out)); print(len(out), "pairs", collections.Counter((r["measure"], r["verdict"]) for r in out if r["method"] == "v2_new"))
if __name__ == "__main__": main()
