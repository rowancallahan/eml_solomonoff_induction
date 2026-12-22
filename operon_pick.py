"""Final pick for every Operon row: pyoperon's own minimum description length (MDL) at the noise sd estimated from the best front member on the training data. Fixed rule, no truth used.
pick(X, y, front) -> dict(mdl = index of the pick (headline), length = index under N log mse + length log N (side column), sd, mdls).   front: regressor.pareto_front_, or stored rows [{"expr", "length", "mse"}, ..]
X, y = the training data of the fit.  expr = get_model_string(tree, 17).  Why no refit is needed: with objectives r2, length the noise sd ("uncertainty") only enters the MDL report, not the search or the optimizer.
sd is floored at 1e-6 sd(y) (noise-free data; Operon computes in float32).  python operon_pick.py [K N] = test (shard K of N): tree and text input against fresh fits with uncertainty=[sd]."""
import sys, re, json, itertools, numpy as np, pyoperon as op

def problem(X, y):
    ds = op.Dataset(np.asfortranarray(np.column_stack((X, y)))); P = op.Problem(ds); t = max(ds.Variables, key=lambda v: v.Index); P.TrainingRange = op.Range(0, ds.Rows); P.TestRange = op.Range(ds.Rows - 1, ds.Rows)
    P.Target = t; P.InputHashes = [v.Hash for v in ds.Variables if v.Hash != t.Hash]; return ds, P, {v.Name: v.Hash for v in ds.Variables if v.Hash != t.Hash}

def parse(s, names):  # two printed forms come back with extra nodes, which would change the description length: a weighted variable, one node, printed (w * X1); a square, printed (u ^ 2) (pow itself is not an allowed symbol)
    st = []  # stack of (nodes of a subtree, is it a folded variable)
    for n in op.InfixParser.Parse(s, names).Nodes:
        k = n.Arity; A = st[len(st) - k:]; del st[len(st) - k:]
        if n.Type == op.Node.Mul().Type and k == 2 and all(len(q) == 1 for q, _ in A) and sum(q[0].IsVariable and not w for q, w in A) == 1 and sum(q[0].IsConstant for q, _ in A) == 1:
            v, c = sorted((q[0] for q, _ in A), key=lambda q: q.IsConstant); v.Value *= c.Value; st.append(([v], True)); continue
        if n.Type == op.Node.Pow().Type: assert len(A[0][0]) == 1 and A[0][0][0].IsConstant and A[0][0][0].Value == 2, s; A, n = A[1:], op.Node.Square()
        st.append(([q for a, _ in A for q in a] + [n], False))
    assert len(st) == 1; return op.Tree(st[0][0]).UpdateNodes()

def pick(X, y, front, sd=None):  # sd given: that noise sd instead of the estimate (sd = 1 is Operon's own default pick)
    X, y = np.asarray(X, float), np.asarray(y, float); n = len(y); ds, P, names = problem(X, y); dt = op.DispatchTable(); rng = op.RandomGenerator(np.uint64(0)); assert front and len(X) == n
    mse = np.array([m["mse"] if "mse" in m else m["mean_squared_error"] for m in front]); sd = sd or float(max(np.sqrt(np.nanmin(mse)), 1e-6 * y.std())); E = op.MinimumDescriptionLengthEvaluator(P, dt, "gauss"); E.Sigma = [sd]; mdls = []; lost = 0
    for m, e2 in zip(front, mse):
        T = m["tree"] if "tree" in m else parse(m["expr"], names); f = np.asarray(op.Evaluate(dt, T, ds, P.TrainingRange), float); I = op.Individual(); I.Genotype = T
        if "expr" in m and "tree" not in m and re.search(r"\b0\.0000000\d*", m["expr"]) and not abs(np.mean((f - y) ** 2) - e2) < 1e-3 * e2 + 1e-9 * y.var(): mdls.append(np.inf); lost += 1; continue  # constant cut by the fixed-decimal print: cannot be scored
        assert not np.isfinite(e2) or abs(np.mean((f - y) ** 2) - e2) < 1e-3 * e2 + 1e-9 * y.var(), ("formula does not reproduce its stored mse: wrong training data or string", np.mean((f - y) ** 2), e2)
        mdls.append(float(E(rng, I)[0]))
    bic = n * np.log(np.maximum(mse, 1e-300)) + np.log(n) * np.array([m["length"] for m in front]); inf = lambda v: np.where(np.isfinite(v), v, np.inf)
    return dict(mdl=int(np.argmin(inf(np.array(mdls)))), length=int(np.argmin(inf(bic))), sd=sd, mdls=mdls, lost=lost)

def test():
    import warnings; warnings.filterwarnings("ignore"); import rand_like as L, bench_rand as BR; from pyoperon.sklearn import SymbolicRegressor
    C = [("classic", 13), ("classic", 163), ("classic", 205), ("classic", 60), ("classic", 110), ("new_forms", 7), ("new_forms", 100), ("new_forms", 150), ("fair_term", 5), ("fair_term", 40), ("fair_term", 99), ("rand", 28), ("rand", 132), ("noise-free", 0)]; same = 0
    for c, i in C[int(sys.argv[1]) if len(sys.argv) > 1 else 0::int(sys.argv[2]) if len(sys.argv) > 2 else 1]:
        if c == "rand": D = BR.sim_rand(i); X, y = D["X"], D["y"]
        elif c == "noise-free": X = np.random.default_rng(0).uniform(1, 3, (200, 2)); y = X[:, 0] * X[:, 1]
        else: X, y = L.cell(c, i)[:2]
        fit = lambda **k: SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=300000, generations=10 ** 6, n_threads=1, random_state=i, **k).fit(X, y)
        a = fit(); S = [dict(expr=a.get_model_string(m["tree"], 17), length=m["length"], mse=float(m["mean_squared_error"])) for m in a.pareto_front_]; t, s = pick(X, y, a.pareto_front_), pick(X, y, json.loads(json.dumps(S)))
        b = fit(uncertainty=[t["sd"]]); F = [b.get_model_string(m["tree"], 17) for m in b.pareto_front_]; assert F == [m["expr"] for m in S], "the front depends on the noise sd"
        fresh = F.index(b.get_model_string(b.model_, 17)); ref = np.array([m["minimum_description_length"] for m in b.pareto_front_]); d = lambda v: np.nanmax(np.abs(np.array(v) - ref) / (1 + np.abs(ref)))
        print(c, i, "front", len(F), "sd %.3g" % t["sd"], "| pick: fresh", fresh, "tree", t["mdl"], "text", s["mdl"], "length rule", t["length"], "| max rel. MDL difference: tree %.1e text %.1e" % (d(t["mdls"]), d(s["mdls"])), flush=True); assert t["mdl"] == fresh == s["mdl"] and d(s["mdls"]) < 1e-4; same += 1
    print("ok", same, "cases")
if __name__ == "__main__": test()
