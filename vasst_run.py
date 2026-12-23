"""VaSST's own code, unchanged (github.com/Roy-SR-007/VaSST at 5111a6b), on the sets of vasst_data.py.   python vasst_run.py quick|train OUT.jsonl    VASST = its checkout, SETS = folder of npz (python vasst_data.py dump SETS), OURS = our rows (seconds per set), NP = 3; resumes.
quick: 0 steps, 5,000 draws ('untrained'), raw and scaled inputs; more draws until our seconds on the set are used ('untrained, our time', raw).   train: the paper's settings, 2,000 steps, then the same draws ('paper').
Every arm gives three picks: lmpse = its repository's score over all draws, rmse = the paper's least in-sample RMSE over the first 2,000; and lmpse64 = the first again, its score function in double precision (in float32 it overflows when two trees are equal), on the 100 best sound draws by each pick.   Scaled = its own option standardize_xy, for training too."""
import os, sys, json, math, time, io, re, subprocess, contextlib, numpy as np; os.environ["OMP_NUM_THREADS"] = "1"
import torch, pandas as pd; sys.path[:0] = [os.environ["VASST"]]; import VaSST as V; torch.set_num_threads(1); T32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
OPS = ["add", "mul", "sub", "div", "exp", "log", "sin", "cos", "sq"]; CFG = dict(lr=5e-5, n_steps=2000, mc_samples=8, grad_clip=1., tau_start=1., tau_end=.5, tau_anneal_steps=1500)
class W:  # a tree as its own evaluator computes it: float32, its safe functions, its tanh limit after every node
    def __init__(s, v, m): s.m, s.v = m, m.stabilize(v)
OP = {o.name: o for o in V.make_operator_set(OPS)}; op = lambda q: lambda s, *o: W(OP[q].fn(s.v, *([a.v for a in o] or [None])), s.m)
for q in ("add", "sub", "mul"): setattr(W, f"__{q}__", op(q))
W.__truediv__ = op("div"); UNA = {q: op(q) for q in ("exp", "log", "sin", "cos", "sq")}
def tree(m, t, X): return eval(t, {"__builtins__": {}}, UNA | {f"x{j}": W(X[:, j], m) for j in {int(q) for q in re.findall(r"\bx(\d+)", t)}}).v
def own(m, tr, be, X): return (be[0] + sum(b * tree(m, t, X) for b, t in zip(be[1:], tr))).double().numpy()
class P:  # the same tree as text
    def __init__(s, t): s.t = t
for q, c in dict(add="+", sub="-", mul="*", truediv="/").items(): setattr(P, f"__{q}__", lambda s, o, c=c: P(f"({s.t} {c} {o.t})"))
TXT = {q: lambda s, w=w: P(w.format(s.t)) for q, w in dict(exp="exp({})", log="log(Abs({}))", sin="sin({})", cos="cos({})", sq="({})**2").items()}
def text(tr, be, sc):  # its printed equation in x1.. of the unscaled inputs
    mx, sx, my, sy = sc; x = lambda j: P(f"x{j + 1}" if sx is None else f"((x{j + 1} - ({float(mx[j])!r}))/{float(sx[j])!r})"); q = [eval(t, {"__builtins__": {}}, TXT | {f"x{j}": x(j) for j in {int(q) for q in re.findall(r"\bx(\d+)", t)}}).t for t in tr]
    return f"{my!r} + {sy!r}*({be[0]!r} + " + " + ".join(f"({b!r})*{t}" for b, t in zip(be[1:], q)) + ")"
def draws(m, X, y, seed, n):
    torch.manual_seed(seed); t = time.time()
    with contextlib.redirect_stdout(io.StringIO()): e, b = V.rank_hard_tree_samples_by_lmpse(m, X, y, n_samples=n, include_intercept=True, jitter=1e-3, top_k=n)[:2]
    assert len(e) == n and (e.sample_id == b.sample_id).all(); return e.merge(b[["sample_id", "intercept"] + [f"tree_{k}" for k in range(3)]], on="sample_id", suffixes=("", "_b")), time.time() - t
def top(n, e):  # the most log p(y | T) can be in exact arithmetic for training error e: b_n >= b0 + RSS / 2, determinant term <= 0
    a = 2 + n / 2; return -n / 2 * math.log(2 * math.pi) + 2 * math.log(2) - a * np.log(2 + n * np.asarray(e, float) ** 2 / 2) + math.lgamma(a) - math.lgamma(2)
def keep(d, n): v = d[d.log_marginal <= (b := top(n, d.rmse)) + 1 + .01 * abs(b)]; q = pd.concat([d.nlargest(1, "lmpse"), v.nlargest(100, "lmpse"), d.nsmallest(100, "rmse")]); return q[~q.index.duplicated()]
def score64(m, r, X, y):  # its own score function in double precision on the same draw
    x, z = X.double(), y.double(); h = V.BLRHyperparams(torch.zeros(4, dtype=x.dtype), torch.eye(4, dtype=x.dtype) * 10, 2., 2.); T = torch.stack([torch.ones(len(z), dtype=x.dtype)] + [tree(m, r[f"tree_{k}"], x) for k in range(3)], 1); return float(V.log_marginal_likelihood_blr(z, T, h, 1e-3)) + r["log_tree_prior"]
def picks(d, m, X, y): c = keep(d, len(y)); s = [score64(m, r, X, y) for _, r in c.iterrows()]; return dict(lmpse=d.loc[d.lmpse.idxmax()], rmse=(q := d[d.sample_id < 2000]).loc[q.rmse.idxmin()], lmpse64=c.iloc[int(np.argmax(s))])
def one(mode, f, seed, secs):
    D = np.load(f); out = []
    for scaled in ([False, True] if mode == "quick" or f.split("/")[-1].startswith(("few", "wide", "laws")) else [False]):
        X, y = D["X"], D["y"]; sc = (X.mean(0), np.maximum(X.std(0, ddof=1), 1e-6), float(y.mean()), float(y.std(ddof=1))) if scaled else (0., None, 0., 1.); cx = lambda A: T32((A - sc[0]) / sc[1] if scaled else A); X, y = cx(X), T32((y - sc[2]) / sc[3])
        torch.manual_seed(seed); m = V.VaSST(X.shape[1], 3, 3, V.make_operator_set(OPS), alpha_split=.95, delta0=2., blr_sigma0_scale=10.); was = [p.detach().clone() for p in m.parameters()]
        def save(arm, d, t, n):
            for pick, r in picks(d, m, X, y).items():
                tr, be = [r[f"tree_{k}"] for k in range(3)], [float(r["intercept"])] + [float(r[f"tree_{k}_b"]) for k in range(3)]; p = lambda A: sc[2] + sc[3] * own(m, tr, be, cx(A)); e = lambda A, g: min(1., float(np.mean((p(A) - g) ** 2) / g.var()))
                fit = float(np.sqrt(np.mean((own(m, tr, be, X) - y.double().numpy()) ** 2))); assert abs(fit - r["rmse"]) < 1e-3 + .01 * r["rmse"], (f, tr, be, fit, r["rmse"])
                out.append(dict(method="vasst " + arm, scaled=scaled, pick=pick, secs=round(t, 1), draws=n, trees=tr, beta=be, rmse_train=float(r["rmse"]) * sc[3], lmpse=float(r["lmpse"]), own_mse_in=e(D["Xt"], D["ft"]), own_mse_ex=e(D["Xe"], D["fe"]), own_rmse_heldout=float(np.sqrt(np.mean((p(D["Xh"]) - D["yh"]) ** 2))) if "Xh" in D else None, expr=text(tr, be, sc), moved=moved))
        moved = 0.
        if mode == "quick":
            d, t = draws(m, X, y, seed + 100_000, 5000); save("untrained", d, t, 5000)
            if not scaled:
                n, a, i = 5000, t, 0
                while a + t < secs: i += 1; e, s = draws(m, X, y, seed + 100_000 + 1000 * i, 5000); a += s; n += 5000; d = pd.concat([keep(d, len(y)), e], ignore_index=True).assign(sample_id=0)  # every draw counts for both picks here
                save("untrained, our time", d, a, n)
        else:
            t = time.time(); V.train_VaSST(m, X, y, V.TrainConfig(**CFG), include_intercept=True, verbose=False, use_progress_bar=False); t = time.time() - t; moved = max(float((p - q).abs().max()) for p, q in zip(m.parameters(), was)); d, s = draws(m, X, y, seed + 100_000, 5000); save("paper", d, t + s, 5000)
    return out
if __name__ == "__main__":
    if sys.argv[1] == "one": print(json.dumps(one(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]))))
    else:
        from multiprocessing.pool import ThreadPool; mode, out = sys.argv[1:]; ours = {f"{r['block']}_{str(r['key']).replace('/', '_')}": r["secs"] for r in map(json.loads, open(os.environ["OURS"]))}; L = json.load(open(os.environ["SETS"] + "/list.json")); assert set(ours) == {q["name"] for q in L}
        done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set(); J = [(1000 + i, q) for i, q in enumerate(L) if q["name"] not in done]; J.sort(key=lambda j: j[1]["order"]); print(len(J), "sets", flush=True)
        def go(j): s, q = j; p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", mode, f"{os.environ['SETS']}/{q['name']}.npz", str(s), str(ours[q["name"]])], capture_output=True, text=True); assert p.returncode == 0, (q, p.stderr[-1500:]); return [json.dumps(dict(block=q["block"], key=q["key"], name=q["name"], seed=s) | r) for r in json.loads(p.stdout.splitlines()[-1])]
        with ThreadPool(int(os.environ.get("NP", 3))) as P, open(out, "a") as f:
            for r in P.imap_unordered(go, J): f.write("\n".join(r) + "\n"); f.flush()
