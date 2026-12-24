"""Pilot: does a GPU find equations that our CPU search misses, per minute of wall time?  Rules and pass limit: notes/gpu_pilot.md.  Runs unchanged on CPU and CUDA.
Arms, equal wall time: 1 soft exp-minus-log trees of fixed depth, hardened; 2 hard trees drawn from the prior; 4 the CPU method (the default version), which stops by itself; 5 the same with restarts from new seeds until the time is used.
The screens of 1 and 2 use float32.  Every answer is an equation of our model with its exact score (model.py, infer.py of CODE, float64, CPU); 1 and 2 share `finish`.
usage: CODE=<a331ec8 + main_next.patch> GAUDIT=<checkout of grid-audit> python diag/gpu_pilot.py check|run|join|report ...   (see the end; the whole GPU job: diag/gpu_job.sh)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, argparse, hashlib, subprocess, numpy as np, torch
HERE, CODE, G = os.path.dirname(os.path.abspath(__file__)), os.path.abspath(os.environ["CODE"]), os.environ["GAUDIT"]; sys.path.insert(0, CODE); import model as M, infer as I, bench_unified as U; np.seterr(all="ignore")
SHA = dict(infer="2721ab422384", model="7bf5d9371f61", bench_unified="f6a5de98659c"); assert all(m.__file__ == f"{CODE}/{n}.py" and hashlib.sha256(open(m.__file__, "rb").read()).hexdigest()[:12] == SHA[n] for n, m in dict(infer=I, model=M, bench_unified=U).items()), "CODE is not the default version"
DEV = f"{HERE}/gpu_pilot_dev.json"; OPS = list(M.BITS); AR = [0, 0] + [1 if o in M.U or o in ("sc", "sh") else 2 for o in OPS]  # tokens: 0 = input, 1 = '1', 2.. = OPS
def law(s): Z = np.load(f"{G}/data_new_laws/block.npz"); assert 850_000 <= s < 850_360; return Z[f"{s}_X"], Z[f"{s}_y"]
def sync(dev): torch.cuda.synchronize() if dev.type == "cuda" else None

def bare(e, ops): return e if e[0] in ("x", "1") else bare(e[1], ops) if e[0] in ops else (e[0], *(bare(c, ops) if isinstance(c, tuple) else c for c in e[1:]))  # without these constant nodes
def finish(m, R, n=40, ncl=5):  # candidates (frozen roots, best first), each also without offsets and without constants -> exact scores -> the best few cleaned (drop or simplify nodes while the score rises) -> the best one proven finite
    R = list(dict.fromkeys(tuple(M.canon(bare(e, o)) for e in r) for r in R[:n] for o in ((), ("sh",), ("sh", "sc")))); n = len(R); P = I.Peel(m, sorted({j for r in R[:n] for e in r for j in I.xv(e)}) or [0]); S = sorted((x for x in (P.exact(0, list(r)) for r in R[:n]) if np.isfinite(x.lp)), key=lambda x: -x.lp)
    for x in S[:ncl]: P.clean(x)
    T = sorted((x for x in [*P.tab.values(), m.score(0, ())] if np.isfinite(x.lp)), key=lambda x: -x.lp); return next(x for x in T if m.finite([x]))
class Top:  # the k best candidates so far, one per structure
    def __init__(s, k): s.k, s.d = k, {}
    def add(s, score, make):  # score: tensor; make(i) -> frozen roots
        for v, i in zip(*(t.tolist() for t in torch.topk(score, min(s.k, len(score))))):
            if np.isfinite(v) and (len(s.d) < s.k or v > min(t[0] for t in s.d.values())) and (r := make(i)): k = tuple(I.split(e)[0] for e in r); s.d[k] = max((v, r), s.d.get(k, (-np.inf,)), key=lambda t: t[0])
        s.d = dict(sorted(s.d.items(), key=lambda t: -t[1][0])[:s.k])
    def best(s): return [r for _, r in s.d.values()]
def evidence(m, C, mask, nth):  # columns (B, K, N), zero where not mask -> log evidence as Model.lev; the linear coefficients are fitted, constants inside the trees are as drawn (a lower bound)
    z = torch.as_tensor(m.z - m.z.mean(), dtype=C.dtype, device=C.device); z = z / z.norm(); big = C.abs().amax((1, 2)); C = C - C.mean(2, keepdim=True); L = C.norm(dim=2); ok = (torch.isfinite(big) & (big < 1e6)) & ((L > 1e-4 * big[:, None]) | ~mask).all(1)
    C = torch.where(ok[:, None, None], C / L.clamp_min(1e-30)[:, :, None], 0.) * mask[:, :, None]; A = C @ C.mT; A = A + torch.diag_embed(1e-5 + 1 - torch.diagonal(A, dim1=1, dim2=2).clamp(0, 1)); c = C @ z; b = torch.linalg.solve_ex(A, c)[0]; rss = ((z - (b[:, None] @ C)[:, 0]) ** 2).sum(1).clamp_min(1e-10)
    K = mask.sum(1); return torch.where(ok & torch.isfinite(rss), m.c0 + (m.N - 1 - K - nth) / 2 * np.log1p(m.N) - (m.N - 1) / 2 * torch.log1p(m.N * rss), -torch.inf)

# ---- arm 2: forests of 1 - 4 roots in prefix order, drawn from the prior: how many of them are plain inputs (share w), the others token by token from the grammar (the mass of the pointers goes to the inputs); all trees of a batch run at once on one stack
def draw(B, L, S, p, w0, dev, g):
    w = torch.tensor([1., .25] + [2. ** -b for b in M.BITS.values()], device=dev); ar = torch.tensor(AR, device=dev); K = torch.multinomial(torch.tensor([.5, .25, .125, .125], device=dev), B, True, generator=g) + 1
    tok = torch.multinomial(w, B * L, True, generator=g).view(B, L); t = torch.arange(L, device=dev)
    plain = ((torch.rand((B, 4), device=dev, generator=g) < w0) & (t[:4] < K[:, None])).sum(1); tok = torch.where(t < plain[:, None], 0, tok); need = K[:, None] + torch.cumsum(ar[tok] - 1, 1); end = (need == 0).int().argmax(1); need = torch.cat([K[:, None], need[:, :-1]], 1); on = t <= end[:, None]
    ok = ((need + ar[tok] - 1)[torch.arange(B, device=dev), end] == 0) & (torch.where(on, need, 0).amax(1) < S); con = torch.randn((B, L), device=dev, generator=g).exp() * (1 - 2 * torch.randint(0, 2, (B, L), device=dev, generator=g)); var = torch.randint(0, p, (B, L), device=dev, generator=g)
    return K[ok], tok[ok], need[ok], on[ok], var[ok], con[ok]
def run_stack(X, D, S):  # tokens from right to left; need = open slots before a token = height of the stack after it, so the first child lies on top
    K, tok, need, on, var, con = D; B, L = tok.shape; V = torch.zeros((B, S, X.shape[1]), device=X.device, dtype=X.dtype)
    F = dict(sq=lambda a: a * a, cube=lambda a: a ** 3, sqrt=torch.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=torch.exp, ln=torch.log, sin=torch.sin, cos=torch.cos, add=torch.add, sub=torch.sub, mul=torch.mul, div=torch.div, eml=lambda a, b: torch.exp(a) - torch.log(b))
    for t in range(L - 1, -1, -1):
        T = torch.where(on[:, t], tok[:, t], -1)
        for k in range(len(AR)):
            i = (T == k).nonzero()[:, 0]
            if not len(i): continue
            h = need[i, t] - 1; o = OPS[k - 2] if k > 1 else ""
            V[i, h] = X[var[i, t]] if k == 0 else torch.ones((), device=X.device, dtype=X.dtype) if k == 1 else con[i, t, None] * V[i, h] if o == "sc" else con[i, t, None] + V[i, h] if o == "sh" else F[o](V[i, h]) if AR[k] == 1 else F[o](V[i, h + 1], V[i, h])
    return V
def prior(m, D):  # Model.lprior of the forests, without the discount for repeated subtrees and roots
    K, tok, need, on, _, _ = D; d = tok.device; cost = torch.tensor([1 + np.log2(m.p), 2.] + [b + (M.CF if o in ("sc", "sh") else 0) for o, b in M.BITS.items()], device=d, dtype=torch.float32) + M.LZ
    low = torch.cat([need[:, :1] + 1, torch.cummin(need, 1)[0][:, :-1]], 1); plain = ((need < low) & (tok == 0) & on).sum(1)  # a root starts where fewer slots are open than ever before
    return torch.lgamma(K + 1.) - np.log(2) * (K + 1 + np.log2(1.25) + (cost[tok] * on).sum(1) + plain * np.log2(M.W0 / m.w) + (K - plain) * np.log2((1 - M.W0) / (1 - m.w)))
def decode(K, tok, var, con):  # one row -> frozen roots
    it = iter(zip(tok, var, con))
    def e(): t, v, c = next(it); return ("x", v) if t == 0 else ("1",) if t == 1 else (OPS[t - 2], *(e() for _ in range(AR[t])), *([c] if OPS[t - 2] in ("sc", "sh") else []))
    return tuple(M.canon(e()) for _ in range(K))
def arm2(m, dev, end, a):
    X = torch.as_tensor(m.X.T, dtype=torch.float32, device=dev); g = torch.Generator(dev).manual_seed(a.seed); top, n = Top(200), 0; nc = torch.tensor([0, 0] + [o in ("sc", "sh") for o in OPS], device=dev).float()
    while time.time() < end:
        D = draw(a.batch, a.length, 8, m.p, m.w, dev, g); K, tok, need, on, var, con = D; V = run_stack(X, D, 8); mask = torch.arange(4, device=dev) < K[:, None]; s = evidence(m, V[:, :4] * mask[:, :, None], mask, (nc[tok] * on).sum(1)) + prior(m, D); n += len(K); top.add(s, lambda i: decode(int(K[i]), *(t[i].tolist() for t in (tok, var, con)))); sync(dev)
    return top.best(), n

# ---- arm 1: complete binary trees of eml(u, v) = exp(u) - ln|v|; every slot is a + b (soft choice of 1 or an input) + c gate child
def forward(q, X, depth, temp, hard=False):  # -> value of the root (B, N), expected size, and (hard) whether in every node in use ln keeps its sign and exp is not cut
    a, b, c, l, g = q; W = torch.nn.functional.one_hot(l.argmax(-1), l.shape[-1]).to(l.dtype) if hard else torch.softmax(l / temp, -1); H = (g > 0).to(g.dtype) if hard else torch.sigmoid(g / temp); f, ok, used, reach = None, None, 0., torch.ones_like(g[:, :1, 0])
    for d in range(depth):  # expected size: slots reached, each input or child used in them
        i = slice(2 ** d - 1, 2 ** (d + 1) - 1); k = H[:, i] * (d < depth - 1); used = used + (reach[:, :, None] * (1 - W[:, i, :, 0] + 2 * k)).sum((1, 2)); reach = (reach[:, :, None] * k).flatten(1)
    for d in range(depth - 1, -1, -1):
        i = slice(2 ** d - 1, 2 ** (d + 1) - 1); s = a[:, i, :, None] + b[:, i, :, None] * (W[:, i] @ X)
        if f is not None: s = s + (c[:, i] * H[:, i])[..., None] * f.view(len(s), 2 ** d, 2, -1)
        u, v = s[:, :, 0], s[:, :, 1]; f = torch.exp(u.clamp(-30, 12)) - .5 * torch.log(v * v + 1e-12)
        if hard: own = (u.amax(-1) < 12) & (u.amin(-1) > -30) & ((v.amin(-1) > 1e-3) | (v.amax(-1) < -1e-3)); ok = own if ok is None else own & (ok.view(len(s), 2 ** d, 2) | (H[:, i] == 0)).all(-1)  # a node and every child it uses
    return f[:, 0], used, None if ok is None else ok[:, 0]
def soft_score(m, X, f, used):  # evidence of y ~ 1 + inputs + f (a sum of roots in our model; `finish` drops the inputs that do not pay) minus the expected price of the size
    Q = torch.linalg.qr(X.mT)[0]; z = torch.as_tensor(m.z, dtype=f.dtype, device=f.device); z = z - z.mean(); z = z / z.norm(); z = z - Q @ (z @ Q); g = f - (f @ Q) @ Q.mT; r = 1 - (z @ z) + (g @ z) ** 2 / (g * g).sum(1).clamp_min(1e-8 * (f * f).sum(1) + 1e-20); return (m.N - 1) / 2 * torch.log1p(m.N * (1 - r).clamp_min(1e-10)) + used * (5 * np.log(2) + np.log(m.N) / 2)
def harden(q, i, sd, depth):  # start i -> (frozen tree, scale, shift): the value of the root = scale * tree + shift.  Constants that such a scale or shift can take over are taken out, or the exact fit would be rank-deficient; tree None: a constant
    a, b, c, l, g = (t[i].tolist() for t in q)
    def node(k):
        def slot(s):  # -> offset, [(coefficient, tree)]
            j = int(np.argmax(l[k][s])); A, T = (a[k][s], [(b[k][s] / sd[j - 1], ("x", j - 1))]) if j else (a[k][s] + b[k][s], [])
            if 2 * k + 2 < 2 ** depth - 1 and g[k][s] > 0: e, w, z = node(2 * k + 1 + s); A += c[k][s] * z; T += [(c[k][s] * w, e)] if e else []
            return A, T
        (A, u), (D, v) = slot(0), slot(1); total = lambda T: ("add", *(("sc", e, w) if w != 1 else e for w, e in T)) if len(T) > 1 else ("sc", T[0][1], T[0][0]) if T[0][0] != 1 else T[0][1]
        shift = -np.log(abs(v[0][0] if v else D) + 1e-300); w = v and ("sh", total([(z / v[0][0], e) for z, e in v]), D / v[0][0])
        if u and v: return ("eml", ("sh", total(u), A), w), 1., shift
        return (("exp", total(u)), float(np.exp(A)), shift) if u else (("ln", w), -1., float(np.exp(A)) + shift) if v else (None, 0., float(np.exp(A)) + shift)
    return node(0)
def sign(e, X):  # ln of a slot that is negative on the data: ln of its negative (we fitted ln|v|); None if the sign changes or exp overflows
    if e[0] in ("x", "1"): return e
    k = [sign(c, X) if isinstance(c, tuple) else c for c in e[1:]]
    if None in k: return None
    if e[0] in ("eml", "exp") and M.ev(k[0], X, None).max() > 700: return None
    if e[0] in ("eml", "ln"):
        v = M.ev(k[-1], X, None)
        if not (v.min() > 0 or v.max() < 0): return None
        if v.max() < 0: k[-1] = ("neg", k[-1])
    return M.canon((e[0], *k))
def arm1(m, dev, end, a):
    sd = m.X.std(0); X = torch.as_tensor(np.vstack([np.ones(m.N), (m.X / sd).T]), dtype=torch.float32, device=dev); g = torch.Generator(dev).manual_seed(a.seed); top, n, k, B = Top(200), 0, 2 ** a.depth - 1, a.batch; rate = 0.
    while time.time() + rate < end or not n:
        t0 = time.time(); R = lambda *s: torch.randn(s, device=dev, generator=g); q = [R(B, k, 2), R(B, k, 2), R(B, k, 2), R(B, k, 2, m.p + 1), R(B, k, 2) - .5]; [t.requires_grad_() for t in q]; opt = torch.optim.Adam(q, lr=.05)
        for i in range(a.steps):  # first 2/3: soft, the temperature falls 1 -> .1 and the price of the size rises; last 1/3: choices fixed, constants only
            u = 1.5 * i / a.steps; hard = u >= 1; f, used, _ = forward(q, X, a.depth, 10 ** -min(u, 1.), hard); loss = soft_score(m, X, f, used * min(u, 1.)); opt.zero_grad(set_to_none=True); loss.nan_to_num(0., 0., 0.).sum().backward()
            nrm = sum((t.grad.nan_to_num(0., 0., 0.) ** 2).flatten(1).sum(1) for t in q if t.grad is not None).sqrt().clamp_min(1.)  # one start cannot disturb another: every start has its own length limit
            for t in q: t.grad = None if t.grad is None or hard and t.dim() == 4 else t.grad.nan_to_num(0., 0., 0.) / nrm.view(-1, *[1] * (t.dim() - 1))
            opt.step()
        with torch.no_grad(): f, used, ok = forward(q, X, a.depth, .1, True); s = -soft_score(m, X, f, used); s = torch.where(ok & torch.isfinite(s), s, -torch.inf)
        q = [t.detach().cpu() for t in q]; top.add(s, lambda i: (h := harden(q, i, sd, a.depth)[0]) and (e := sign(h, m.X)) and (e, *(("x", j) for j in range(m.p)))); n += B; sync(dev); rate = time.time() - t0
    return top.best(), n

# ---- arms 4 and 5: the CPU method
def cpu(m, dev, end, a):  # arm 5: no new start with under 5% of the time left
    L, n = [], 0
    while not L or a.arm == 5 and end - time.time() > .05 * a.seconds: d = U.fit1(m.X, m.y, "normal", budget=.92 * (end - time.time()), seed=len(L), max_gb=8); L.append(d["st0"]); n += d["n_scored"]
    a.starts = len(L); return max(L, key=lambda x: x.lp), n
def machine(dev):  # GPU model, driver, versions: into every row
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.splitlines()[0].split(", ") if dev.type == "cuda" else ["CPU", None]; assert dev.type == "cpu" or torch.cuda.get_device_name(0) in q[0] or q[0] in torch.cuda.get_device_name(0), q
    return dict(gpu=q[0], driver=q[1], torch=torch.__version__, cuda=torch.version.cuda, pilot=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16])
def join(out, files, J):  # the pieces (gpu_piece_*.tar.gz, or .jsonl files) -> one file; nothing is graded here
    import tarfile, collections; R = []
    for f in files:
        if f.endswith(".jsonl"): R += [json.loads(l) | dict(piece=os.path.basename(f)) for l in open(f)]; continue
        z = tarfile.open(f); R += [json.loads(l) | dict(piece=os.path.basename(f)) for n in z.getnames() if n.endswith(".jsonl") for l in z.extractfile(n)]
    where = collections.defaultdict(list); [where[r["arm"], r["seed"]].append(r["piece"]) for r in R]; double = {k: v for k, v in where.items() if len(v) > 1}; assert not double, ("double: leave one of the files out", double)
    for k in sorted({r["arm"] for r in R}):
        Q = [r for r in R if r["arm"] == k]; miss = sorted({l["seed"] for l in J} - {r["seed"] for r in Q}); assert not miss, (f"arm {k}: laws missing", miss)
        for c in ("gpu", "limit", "pilot", "torch", "args"): v = {json.dumps(r[c], sort_keys=True) for r in Q}; assert len(v) == 1, (f"arm {k}: different {c}", v)
        print(f"arm {k}: {len(Q)} laws, {Q[0]['gpu']}, drivers {sorted({str(r['driver']) for r in Q})}, per second {min(r['per_sec'] for r in Q):,} to {max(r['per_sec'] for r in Q):,}, memory at most {max(r['gb'] or 0 for r in Q)} GB")
    assert not os.path.exists(out); open(out, "w").write("".join(json.dumps(r) + "\n" for r in sorted(R, key=lambda r: (r["arm"], r["seed"])))); print("JOINED", len(R), "rows ->", out)
def one(s, a, dev):
    m = I.Model(*law(s), "normal"); t = time.time(); end = t + a.seconds; m.t_end, m.budget = end, a.seconds
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
    if a.arm < 3: r, n = (arm1 if a.arm == 1 else arm2)(m, dev, end - .15 * a.seconds, a); ts = time.time() - t; st = finish(m, r)
    else: st, n = cpu(m, dev, end, a); ts = time.time() - t
    secs = time.time() - t; m.t_end = np.inf; assert np.isfinite(st.lp) and m.finite([st]) and secs < 1.05 * a.seconds + 10, (s, st.lp, secs)
    return dict(seed=s, arm=a.arm, secs=round(secs, 1), limit=a.seconds, lp=float(st.lp), key=U.key(st), trees=n, per_sec=round(n / ts), starts=getattr(a, "starts", None), gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None, device=str(dev), args=dict(batch=a.batch, steps=a.steps, depth=a.depth, length=a.length, seed=a.seed)) | machine(dev)
def check(a, dev):  # screen against the exact score; soft trees against their hardened form; on CUDA one full batch of each arm
    s = json.load(open(DEV))["laws"][0]["seed"]; m = I.Model(*law(s), "normal"); g = torch.Generator(dev).manual_seed(0); X = torch.as_tensor(m.X.T, dtype=torch.float64, device=dev); D = draw(4000, 15, 8, m.p, m.w, dev, g); K, tok, need, on, var, con = D; V = run_stack(X, D, 8); bad, gap, pr = 0, [], prior(m, D); eq = []
    mask = torch.arange(4, device=dev) < K[:, None]; free = torch.tensor([o in ("sc", "sh") for o in OPS], device=dev); nf = ((tok > 1) & on & free[(tok - 2).clamp_min(0)]).sum(1); E = evidence(m, V[:, :4] * mask[:, :, None], mask, nf)
    for i in range(len(K)):
        R = decode(int(K[i]), *(t[i].tolist() for t in (tok, var, con))); v = np.array([M.ev(e, m.X, None) for e in R]); w = V[i, :len(R)].flip(0).cpu().numpy(); same = np.isfinite(v).all()
        if same and np.abs(v).max() < 1e6: bad += not np.allclose(v, w, rtol=1e-9, atol=1e-9)
        if nf[i] == 0 and torch.isfinite(E[i]) and len(set(R)) == len(R): x = m.score(0, R); np.isfinite(x.lp) and (gap.append(x.lev - float(E[i])), eq.append(x.lpr - float(pr[i])))
    gap = np.sort(gap); print("arm 2:", len(K), "of 4,000 draws complete,", bad, "with other values (rounding: sin of a huge number);", len(gap), "constant-free forests: exact minus screened evidence, smallest %.3f, median %.3f, largest %.3f nats" % (gap[0], np.median(gap), gap[-1])); assert bad < .002 * len(K) and len(gap) > 100 and gap[0] > -.01 and np.quantile(gap, .95) < .5; print("arm 2: exact minus screened prior: smallest %.4f, equal in %d of %d (else a repeated subtree is cheaper)" % (min(eq), np.sum(np.abs(eq) < 1e-3), len(eq))); assert min(eq) > -1e-3 and np.mean(np.abs(eq) < 1e-3) > .8
    k, B, sd = 2 ** 3 - 1, 2000, m.X.std(0); R = lambda *s: torch.randn(s, device=dev, generator=g, dtype=torch.float64); q = [.3 * R(B, k, 2), .3 * R(B, k, 2), .3 * R(B, k, 2), R(B, k, 2, m.p + 1), R(B, k, 2)]; f = forward(q, torch.as_tensor(np.vstack([np.ones(m.N), (m.X / sd).T]), device=dev), 3, .1, True); f, ok = f[0].cpu().numpy(), f[2].tolist(); n = fit = 0
    for i in np.flatnonzero(ok):
        h, w, z = harden([t.cpu() for t in q], i, sd, 3); e = h and sign(h, m.X)
        if h: assert e; n += 1; fit += np.isfinite(I.Peel(m, range(m.p)).exact(0, [e]).lp); assert np.allclose(w * M.ev(e, m.X, None) + z, f[i], rtol=1e-6, atol=1e-6), (e, f[i][:3])
    assert n > 20; print("arm 1:", n, "of", B, "random hard trees valid; hardened equations have the values of the tensor code;", fit, "have an exact score")
    if dev.type == "cuda":
        for k, f in ((2, arm2), (1, arm1)):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b = argparse.Namespace(**vars(a) | dict(arm=k, batch=a.batch or BATCH[k], steps=20)); m.t_end, t = np.inf, time.time(); r, n = f(m, dev, time.time() + 1, b); u, v = torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.get_device_properties(0).total_memory / 2 ** 30; print("arm %d, full batch: %.1f of %.1f GB, %d %s in %.1f s" % (k, u, v, n, "starts x 20 steps" if k == 1 else "forests", time.time() - t)); assert u < .8 * v and r
    print("CHECK PASSED", flush=True)
BATCH = {1: 10_000, 2: 200_000, 4: 0, 5: 0}
if __name__ == "__main__":
    P = argparse.ArgumentParser(); A = P.add_argument; A("what", choices=("check", "run", "join", "report")); A("files", nargs="*"); A("--arm", type=int, choices=(1, 2, 4, 5)); A("--device", default="cuda"); A("--seconds", type=float, default=600); A("--batch", type=int, help="default 10,000 starts (arm 1), 200,000 forests (arm 2)"); A("--steps", type=int, default=600); A("--depth", type=int, default=4); A("--length", type=int, default=15); A("--seed", type=int, default=0); A("--shard", default="0/1", help="K/N: laws K, K + N, ..; K may be a list: 1,2/20"); A("--only", type=int, default=99); A("--out"); a = P.parse_args(); J = json.load(open(DEV))["laws"]
    if a.what in ("check", "run"):
        dev = torch.device(a.device); assert dev.type == "cpu" or torch.cuda.is_available(), "no CUDA device found (CPU: --device cpu)"; assert torch.zeros(1, device=dev).device.type == dev.type; torch.set_num_threads(1)
        print("torch", torch.__version__, "CUDA", torch.version.cuda, "|", subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip() if dev.type == "cuda" else "CPU", flush=True)
    if a.what == "check": check(a, dev)
    if a.what == "run":
        assert a.arm and a.out; a.batch = a.batch or BATCH[a.arm]; ks, n = a.shard.split("/"); ks = list(map(int, ks.split(","))); n = int(n); assert len(set(ks)) == len(ks) and max(ks) < n; done = {(r["seed"], r["arm"], r["limit"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
        for s in [l["seed"] for i, l in enumerate(J[:a.only]) if i % n in ks]:
            if (s, a.arm, a.seconds) not in done: r = one(s, a, dev); print({k: v for k, v in r.items() if k not in ("lp", "key")}, flush=True); open(a.out, "a").write(json.dumps(r) + "\n")  # no score in the log
    if a.what == "join": join(a.files[0], a.files[1:], J)
    if a.what == "report":
        L = [r for f in a.files for r in map(json.loads, open(f))]; R = {(r["seed"], r["arm"]): r for r in L}; assert len(R) == len(L), "a law twice"; T = {l["seed"]: l["lp_truth"] for l in J}; assert len({r["limit"] for r in R.values()}) == 1, "rows with different time limits"
        F = {}; [F.setdefault(k, set()) for _, k in R]
        for k in F: assert {s for s, j in R if j == k} == set(T), f"arm {k}: laws missing"; F[k] = {s for s in T if R[s, k]["lp"] >= T[s] - 1}; print(f"arm {k}: found {len(F[k])} of {len(T)}, {np.median([R[s, k]['secs'] for s in T]):.0f} s in the median")
        for k in sorted({1, 2} & set(F)): new, lost = F[k] - F[5], F[5] - F[k]; print(f"arm {k} against arm 5: new {sorted(new)}, lost {sorted(lost)}: {'PASSED' if len(new) >= 3 and len(F[k]) >= len(F[5]) else 'dropped'}")
