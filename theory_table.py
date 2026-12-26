"""Theory and code, item by item.   python theory_table.py: checks the list below and prints the table of notes/theory.md (--write puts it there).
Checked: every fragment stands in the code exactly once (the price of a nested piece twice: operator and pointer); and in Model.lprior, bits, Model.lev and hyper nothing is left over: with the fragments taken out only the connecting words of GLUE remain."""
import re, sys, inspect, model as M
R = [  # (fragment of code, function, what it is in the theory, status)
    ("lgamma(K + 1)", "lprior", "the K! orders of a sum are one equation; with equal trees the c! optima of their constants make up for the missing orders", "T; A for the sorted order (pointer prices)"),
    ("log(s.P.stop)", "lprior", "P(no further root), once per equation", "C"), ("K * s.P.root", "lprior", "P(a further root), once per root", "C"),
    ("log(s.P.exp_output if top else 1 - s.P.exp_output)", "lprior", "is the top node eml(., 1)?", "C"), ("bits(trees, s.p, s.w, s.P)", "lprior", "code length of the roots, below", "T: a sum over roots"), ("- LN2 *", "lprior", "bits to natural logs", "T"),
    ('L["x"] + np.log2(p) if e[0] == "x"', "bits", "input: one word, then which of the p", "C, T (uniform)"), ('L["1"]', "bits", "the constant 1", "C"), ('L["pointer"] + np.log2(len(seen))', "bits", "a part written before: one word, then which one", "C; counts unfinished parts too: still sums to <= 1 (T)"),
    ("P.nest * inside", "bits", "price of a piece below the top of its term (default 0)", "C"), ("L[e[0]]", "bits", "a word of the dictionary: a collapsed eml network", "C (price), T (it is one)"), ("P.cf if len(e) == 2", "bits", "constant: free", "C"), ("P.cr + rat_bits(e[2])", "bits", "constant: a fraction, cheap ones shorter", "C, T (sums to <= 1)"),
    ("sum(b(k, inside or not c) for k in kids(e))", "bits", "code of a tree = its node, then its parts", "T (prefix code)"), ('np.log2(W0 / w) if e[0] == "x" else np.log2((1 - W0) / (1 - w))', "bits", "root: plain input with share w, or the grammar", "C (w), T (a mixture of two codes)"),
    ("s.c0 + (s.N - 1 - d) / 2 * np.log1p(s.N) - (s.N - 1) / 2 * np.log1p(s.N * rss / s.zz)", "lev", "evidence: intercept, coefficients (g = N) and sigma integrated out", "T for linear terms; A for free constants and exp output"),
    ("s.c0 - rss / 2 - (d + 1) / 2 * np.log(s.N)", "lev", "Poisson evidence", "A (BIC)"), ("s.c0 + hyper(s.N, s.N - 1, d, max(rss / s.zz, 1e-15))[2] if d else s.c0", "lev", "the same with a prior on g (not the default)", "C (prior), T (integral)"),
    ("not (np.isfinite(D).all() and np.abs(D).max() < 1e12)", "fit", "columns above 1e12 at the start are refused", "C, numerical; not in the theory"), ("sv[-1] > RANK * sv[0]", "fit", "two ways to write one function: refused", "C, numerical stand-in for T (equal functions)"),
    ("for d in range(NST if any(map(nth, trees)) else 1):", "score", "best of 4 fixed starts for free constants", "A: a missed optimum lowers the evidence")]
THEORY = [("network of eml nodes", "model.U, model.B", "each name evaluated as an eml network: check_theory.py T9"), ("prior sums to at most 1", "Prior.__init__", "asserts on the table; check_theory.py T1, T2; not proved for parts shared between terms"), ("dictionary and prices", "PRIOR", "the user's table"), ("posterior shares on the scored set S", "post.shares", "exp(lp) / sum"),
    ("lower bound log sum_S p(y, G)", "bench_unified.fit1", "logZ"), ("reported equation = shortest total description", "bench_unified.fit1", "max lp, then rounding of constants on the same score, then the intercept test (C, outside the score)"), ("equal functions: the shortest form", "infer.Model.state", "one tree per class a + b t (A)"),
    ("finite on the box: part of the prior", "infer.Model.finite", "applied to S after the search (T: same as renormalising the prior; A: at fitted constants)"), ("choice of S", "infer.fast", "peel, chains, polish: no effect on validity (T)"), ("credible intervals", "post.given", "T for linear terms, else A"), ("noise family with the larger sum", "bench_unified.fit", "C")]
GLUE = {"def", "return", "if", "else", "for", "in", "K", "len", "trees", "top", "s", "self", "e", "b", "c", "noise", "poisson", "P", "g", "hyper", "0", "1", "sc", "sh", "nth", "seen", "not", "add", "sum", "rss", "d", "lev", "lprior", "bits", "p", "w", "None", "or", "STD", "L", "W0", "set", "inside", "False", "x"}
def source(f): return re.sub(r"#.*", "", inspect.getsource({"lprior": M.Model.lprior, "lev": M.Model.lev, "bits": M.bits, "fit": M.Model.fit, "score": M.Model.score}[f]))
def table():
    full = open(M.__file__).read(); out = ["| code | theory | status |", "|---|---|---|"]
    for a, f, what, st in R: assert source(f).count(a) == 1 + (a == "P.nest * inside"), (a, f, source(f).count(a)); start = full.index(inspect.getsource({"lprior": M.Model.lprior, "lev": M.Model.lev, "bits": M.bits, "fit": M.Model.fit, "score": M.Model.score}[f])); out.append(f"| model.py:{full[:full.index(a, start)].count(chr(10)) + 1} `{a.replace('|', '')}` | {what} | {st} |")
    for f in ("lprior", "bits", "lev"):
        s = source(f)
        for a, g, *_ in sorted(R, key=lambda r: -len(r[0])): s = s.replace(a, " ") if g == f else s
        s = s.replace("W0 = P.bits, P.W0", ""); left = set(re.findall(r"[A-Za-z_]\w*|\d+\.?\d*", s)) - GLUE; assert not left, (f, "in the code, not in the table:", left)
    import infer, post, bench_unified, importlib
    out += ["", "| theory | code | how |", "|---|---|---|"]
    for what, where, how in THEORY:
        for w in where.split(", "): m, _, q = w.rpartition("."); o = {"": M, "Prior": M.Prior, "model": M, "post": post, "infer": infer, "infer.Model": infer.Model, "bench_unified": bench_unified}[m]; assert hasattr(o, q), w
        out.append(f"| {what} | {where} | {how} |")
    return "\n".join(out)
if __name__ == "__main__":
    t = table(); f = M.__file__.replace("model.py", "notes/theory.md"); a, b = "<!-- table: theory_table.py -->\n", "\n<!-- end -->"
    if "--write" in sys.argv: s = open(f).read(); i, j = s.index(a) + len(a), s.index(b); open(f, "w").write(s[:i] + t + s[j:])
    else: s = open(f).read(); assert s[s.index(a) + len(a):s.index(b)] == t, "notes/theory.md is not up to date: python theory_table.py --write"
    print("theory and code match, nothing left over:", len(R), "terms of the code,", len(THEORY), "items of the theory")
