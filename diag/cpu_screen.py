"""Cheaper CPU version of arm 2 of gpu_pilot.py (rule: notes/cpu_screen.md): roots drawn from the prior, computed once, all pairs of them scored from the matrix of their products, each with every set of at most two plain inputs.
usage: CODE=.. GAUDIT=.. python diag/cpu_screen.py check | speed SEED.. (laws from 850,300 on) | run OUT [SECONDS] | report OUT OLD.jsonl..   One thread."""
import os, sys, json, time, itertools, math, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import gpu_pilot as P, torch; M, I = P.M, P.I; torch.set_num_threads(1); LN2 = math.log(2)
DRAW, BATCH, SIZE, BLOCK, MAXZ = .5, 20_000, 20_000, 1000, 2  # share of the time for drawing, roots per batch, roots in the table (for 11 sets of plain inputs; fewer sets: more, the same work), rows of it at once, plain inputs beside a pair
def draw(B, L, S, p, g):  # P.draw for one root that is no plain input
    w = torch.tensor([1., .25] + [2. ** -b for b in M.BITS.values()]); ar = torch.tensor(P.AR); tok = torch.multinomial(w, B * L, True, generator=g).view(B, L); need = 1 + torch.cumsum(ar[tok] - 1, 1); end = (need == 0).int().argmax(1); need = torch.cat([torch.ones(B, 1, dtype=need.dtype), need[:, :-1]], 1); on = torch.arange(L) <= end[:, None]
    ok = ((need + ar[tok] - 1)[torch.arange(B), end] == 0) & (torch.where(on, need, 0).amax(1) < S) & (end > 0); con = torch.randn((B, L), generator=g).exp() * (1 - 2 * torch.randint(0, 2, (B, L), generator=g)); return [t[ok] for t in (tok, need, on, torch.randint(0, p, (B, L), generator=g), con)]
class Screen:
    def __init__(s, m, seed=0):
        s.m, s.g, s.n, s.new, s.scored = m, torch.Generator().manual_seed(seed), 0, 0, 0; s.X = torch.as_tensor(m.X.T, dtype=torch.float32); s.cost = torch.tensor([1 + np.log2(m.p), 2.] + [b + (M.CF if o in ("sc", "sh") else 0) for o, b in M.BITS.items()], dtype=torch.float32) + M.LZ; s.nc = torch.tensor([0, 0] + [o in ("sc", "sh") for o in P.OPS]).float()
        z = m.z - m.z.mean(); s.z = (z / np.linalg.norm(z)).astype(np.float32); x = m.X.T - m.X.T.mean(1, keepdims=True); s.Z = [(q, np.linalg.qr(x[list(q)].T)[0].astype(np.float32)) for k in range(MAXZ + 1) for q in itertools.combinations(range(m.p), k) if np.linalg.matrix_rank(x[list(q)]) == k]
        s.size = int(SIZE * math.sqrt(11 / len(s.Z))); s.C, s.price, s.rows, s.seen, s.top = np.zeros((0, m.N), np.float32), np.zeros(0, np.float32), [], {}, P.Top(200)
    def forest(s, k, q):  # log prior and price of k roots and the plain inputs q, without the prices of the roots; the number of fitted reals is in it
        K = k + len(q); return s.m.c0 + (s.m.N - 1 - K) / 2 * math.log1p(s.m.N) + math.lgamma(K + 1) - LN2 * (K + 1 + math.log2(1.25) + len(q) * (float(s.cost[0]) + math.log2(M.W0 / s.m.w)))
    def grow(s):  # one batch: columns, one of equal ones (the cheapest), the best alone with every q, then the table: half the cheapest, half the best alone
        D = draw(BATCH, 15, 8, s.m.p, s.g); tok, need, on, var, con = D; s.n += len(tok); V = P.run_stack(s.X, (torch.ones(len(tok)), *D), 8)[:, 0].numpy(); big = np.abs(V).max(1); price = (LN2 * ((s.cost[tok] * on).sum(1) + math.log2((1 - M.W0) / (1 - s.m.w))) + (s.nc[tok] * on).sum(1) * math.log1p(s.m.N) / 2).numpy()
        with np.errstate(all="ignore"): V = V - V.mean(1, keepdims=True); L = np.linalg.norm(V, axis=1); ok = np.isfinite(big) & (big < 1e6) & (L > 1e-4 * big)
        V, price, ix = V[ok] / L[ok, None], price[ok], np.flatnonzero(ok); key = np.round(V[:, :6] * np.sign(V[:, :1]) * 2e3).astype(np.int32); keep = []
        for j in np.argsort(price, kind="stable"):
            if (b := key[j].tobytes()) not in s.seen: s.seen[b] = price[j]; keep.append(j)
        V, price, ix = V[keep], price[keep], ix[keep]; s.new += len(ix); new = [(tok[i].numpy(), var[i].numpy(), con[i].numpy()) for i in ix]; alone = np.full(len(ix), -np.inf, np.float32); c = V @ s.z
        for q, Q in s.Z:
            H = V @ Q; h = Q.T @ s.z; n = 1 - (H * H).sum(1); r = c - H @ h; rss = np.maximum(1 - h @ h - np.where(n > 1e-4, r * r / np.maximum(n, 1e-4), 0), 1e-10); v = s.forest(1, q) - (s.m.N - 1) / 2 * np.log1p(s.m.N * rss) - price; alone = np.maximum(alone, v); s.scored += len(v); s.add(v, lambda i: (new[i],), q)
        s.C, s.price, s.rows, s.alone = np.r_[s.C, V], np.r_[s.price, price], s.rows + new, np.r_[getattr(s, "alone", np.zeros(0, np.float32)), alone]
        if len(s.price) > s.size: k = np.unique(np.r_[np.argsort(s.price, kind="stable")[:s.size // 2], np.argsort(-s.alone, kind="stable")[:s.size // 2]]); s.C, s.price, s.alone, s.rows = s.C[k], s.price[k], s.alone[k], [s.rows[i] for i in k]
    def add(s, v, roots, q):
        d = s.top.d.values(); w = min(t[0] for t in d) if len(d) == s.top.k else -np.inf
        if v.max() > w: s.top.add(torch.as_tensor(np.where(v > w, v, -np.inf)), lambda i: (*(P.decode(1, *(t.tolist() for t in r))[0] for r in roots(i)), *(("x", j) for j in q)))
    def pairs(s, end):  # all pairs, the cheapest roots first, until the time is up
        o = np.argsort(s.price, kind="stable"); C, pr, c = s.C[o], s.price[o], s.C[o] @ s.z; A = -(s.m.N - 1) / 2; W = [(q, C @ Q, Q.T @ s.z) for q, Q in s.Z]; W = [(q, H, 1 - (H * H).sum(1), c - H @ h, 1 - h @ h) for q, H, h in W]
        for a in range(0, len(o), BLOCK):
            if time.time() > end: break
            G = C[a:a + BLOCK] @ C[:a + BLOCK].T; k, l = G.shape
            for q, H, n, r, r0 in W:
                g = G - H[a:a + BLOCK] @ H[:l].T if q else G.copy(); u, x, nn, y = n[a:a + BLOCK, None], r[a:a + BLOCK, None], n[:l], r[:l]; d = u * nn - g * g; bad = ~(d > 1e-3 * u * nn) | (u < 1e-3) | (nn < 1e-3); g *= -2 * x * y; g += x * x * nn; g += y * y * u; d[bad] = 1; g /= d; g[bad] = 0; np.subtract(r0, g, out=g); np.maximum(g, 1e-10, out=g); g *= s.m.N; np.log1p(g, out=g); g *= A; g -= pr[a:a + BLOCK, None]; g -= pr[:l]
                j = g.argmax(1); v = g[np.arange(k), j] + s.forest(2, q); s.scored += k * l - k * k // 2; s.add(v, lambda i: (s.rows[o[a + i]], s.rows[o[j[i]]]), q)
            s.done = a + k
        return s
    def run(s, seconds):
        t = time.time()
        while time.time() < t + DRAW * seconds: s.grow()
        return s.pairs(t + seconds)
def answer(m, seconds, last=90):
    m.t_end = np.inf; t = time.time(); s = Screen(m).run(seconds); d = time.time() - t; m.t_end = time.time() + last; st = P.finish(m, s.top.best()); return s, st, d, time.time() - t - d
def check():  # the screen's score of single roots and pairs against the exact score, for forests without free constants
    m = I.Model(*P.law(850300), "normal"); s = Screen(m); [s.grow() for _ in range(3)]; s.pairs(np.inf); gap = []
    for R, v in [(r, v) for v, r in s.top.d.values()]:
        if not any(map(M.nth, (I.split(e)[0] for e in R))) and len(set(R)) == len(R) and np.isfinite((x := m.score(0, tuple(sorted(R, key=repr)))).lp): gap.append(x.lp - v)
    print("exact minus screened, constant-free forests:", len(gap), np.percentile(gap, [0, 50, 100]).round(3), "| table", len(s.price), "of", s.n, "drawn,", s.new, "different"); assert len(gap) > 10 and min(gap) > -.05
def speed(*seeds):
    for q in seeds: assert int(q) >= 850300; m = I.Model(*P.law(int(q)), "normal"); s, st, d, e = answer(m, 51.); print(q, "p", m.p, f"screen {d:.1f} s, last step {e:.1f} s, drawn {s.n:,}, different {s.new:,}, table {len(s.price):,}, used {s.done:,}, forests scored {s.scored:,}", flush=True)  # no score, no equation
def run(out, seconds=51.):
    J = json.load(open(P.DEV))["laws"]; assert not os.path.exists(out)
    for l in J: m = I.Model(*P.law(l["seed"]), "normal"); s, st, d, e = answer(m, float(seconds)); open(out, "a").write(json.dumps(dict(seed=l["seed"], lp=float(st.lp), key=P.U.key(st), screen=round(d, 1), last=round(e, 1), drawn=s.n, new=s.new, table=len(s.price), used=s.done, scored=s.scored)) + "\n"); print(l["seed"], round(d, 1), round(e, 1), flush=True)
def report(new, *old):
    T = {l["seed"]: l["lp_truth"] for l in json.load(open(P.DEV))["laws"]}; A = {r["seed"]: r for r in map(json.loads, open(new))}; B = {r["seed"]: r for f in old for r in map(json.loads, open(f))}; assert set(A) == set(B) == set(T); near = sum(A[s]["lp"] >= B[s]["lp"] - 1 for s in T); fa, fb = ({s for s in T if Q[s]["lp"] >= T[s] - 1} for Q in (A, B))
    for s in sorted(T): print(s, f"truth {T[s]:.1f} | old {B[s]['lp']:.1f} | new {A[s]['lp']:.1f}", A[s]["key"][:70])
    print(f"not over 1 nat below the old answer: {near} of 20 (14 needed); found {len(fa)} (6 needed; old {len(fb)}); only new {sorted(fa - fb)}, only old {sorted(fb - fa)}\n-> {'PASSED' if near >= 14 and len(fa) >= 6 else 'NOT PASSED: dropped'}")
if __name__ == "__main__": dict(check=check, speed=speed, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
