"""Neural first guess: q(roots, top, depth | data), trained on prior tasks only (prior_data.py). Optional: nothing in the target depends on it.
usage: python neural_net.py ARCH TRAIN.npz TEST.npz STEPS N OUT.npz   (ARCH: deepsets | settransformer | corr | deepcorr)
Encoder: a set of <= 128 rows (4 input slots, y, ln y) -> z. deepsets: row MLP, mean + max pool. settransformer: 2 ISAB layers (16 inducing points) + mean / max pool.
corr: |corr| of z(y), z(ln y) with a fixed bank of 1- and 2-input columns -> MLP. deepcorr: deepsets + corr. Decoder: logit(shape s on slots tau) = e_s . (z P_tau) + c_s, softmax over all (s, tau)
(a tied output: the same shape embedding on every slot assignment); target = uniform over the true roots. Heads: top (exp or not), max depth 0-4. Inference is numpy."""
import sys, pickle, numpy as np
from prior_data import TAU, S, M
SH = pickle.load(open("net_shapes.pkl", "rb")); import graph_eml as G
AR, AT = np.array([len(G.xvars(s)) for s in SH]), np.array([len(t) for t in TAU]); GR = [(np.flatnonzero(AR == a), np.flatnonzero(AT == a)) for a in (1, 2, 3)]; D, E = 128, 48
VS, VT = (np.concatenate(c) for c in zip(*[(np.repeat(i, len(j)), np.tile(j, len(i))) for i, j in GR])); IDX = -np.ones((len(SH), len(TAU)), int); IDX[VS, VT] = np.arange(len(VS))  # the valid outputs (shape s on slots tau), flat
BANK = [lambda x: x, np.square, lambda x: x ** 3, np.exp, lambda x: np.exp(-x), np.sin, np.cos, lambda x: np.sin(2 * x), lambda x: np.cos(2 * x), lambda x: np.log(np.abs(x) + 1e-2), lambda x: np.sqrt(np.abs(x)), lambda x: 1 / (np.abs(x) + .05), lambda x: 1 / (1 + x * x)]

def bank(P):  # (B, M, 11) -> correlations of z(y) and z(ln y) with 13 x 4 single and 4 x 6 (+ 6) pair columns
    x, w = np.clip(np.sinh(P[..., :S]), -20, 20), P[..., -1:]; F = [f(x) for f in BANK]; I = [(i, j) for i in range(S) for j in range(S) if i < j]
    F += [np.stack([f(x[..., i], x[..., j]) for i, j in I], -1) for f in (np.multiply, lambda a, b: a / (np.abs(b) + .05), lambda a, b: b / (np.abs(a) + .05), lambda a, b: np.sin(a) * b, lambda a, b: np.exp(np.clip(a - b, -9, 9)))]
    F = np.clip(np.concatenate(F, -1), -1e6, 1e6); n = w.sum(1, keepdims=True); c = lambda v: (v - (v * w).sum(1, keepdims=True) / n) * w; F = c(F); F = F / (np.sqrt((F ** 2).sum(1, keepdims=True)) + 1e-6)
    Y = c(P[..., 2 * S:2 * S + 2]); Y = Y / (np.sqrt((Y ** 2).sum(1, keepdims=True)) + 1e-6); return np.nan_to_num(np.einsum("bmf,bmy->bfy", F, Y)).reshape(len(P), -1).astype("f4")

def init(arch, rng):
    W = {}; lin = lambda n, a, b: W.update({n: rng.normal(0, a ** -.5, (a, b)).astype("f4"), n + "b": np.zeros(b, "f4")}); nz = 0
    if arch in ("deepsets", "deepcorr"): lin("r1", 2 * S + 2 + 10, D); lin("r2", D, D); lin("r3", D, D); nz += 2 * D
    if arch == "settransformer":
        lin("r1", 2 * S + 2 + 10, D); nz += 2 * D
        for l in "ab":
            W["I" + l] = rng.normal(0, .5, (16, D)).astype("f4")
            for h in "12": [lin(k + h + l, D, D) for k in ("q", "k", "v", "o")]
    if arch in ("corr", "deepcorr"): nz += 2 * (len(BANK) * S + 5 * 6)
    lin("z1", nz + 10, 2 * D); lin("z2", 2 * D, 2 * D); lin("P", 2 * D, len(TAU) * E); lin("top", 2 * D, 1); lin("dep", 2 * D, 5); W["e"] = rng.normal(0, E ** -.5, (len(SH), E)).astype("f4"); W["c"] = np.zeros((len(SH), 1), "f4"); return W

def apply(arch, W, P, C, g, xp=np):  # -> logits (B, valid outputs), top logit, depth logits
    L = lambda n, h: h @ W[n] + W[n + "b"]; relu = lambda h: xp.maximum(h, 0); w = P[..., -1:]; z = [g]
    if arch != "corr":
        h = relu(L("r1", xp.concatenate([P[..., :-1], xp.broadcast_to(g[:, None], (*P.shape[:2], 10))], -1)))
        if arch == "settransformer":
            def att(n, a, b, m):  # 4-head attention of a on b (mask m) + residual
                q, k, v = (L(x + n, y).reshape(*y.shape[:2], 4, D // 4) for x, y in (("q", a), ("k", b), ("v", b))); s = xp.einsum("bihd,bjhd->bhij", q, k) / (D // 4) ** .5 - 1e9 * (1 - m[:, None, None, :, 0])
                s = xp.exp(s - s.max(-1, keepdims=True)); s = s / s.sum(-1, keepdims=True); h = a + xp.einsum("bhij,bjhd->bihd", s, v).reshape(a.shape); return h + relu(L("o" + n, h))
            for l in "ab": u = xp.broadcast_to(W["I" + l][None], (len(P), 16, D)); h = att("2" + l, h, att("1" + l, u, h, w), xp.ones((len(P), 16, 1)))
        else: h = h + relu(L("r2", h)); h = h + relu(L("r3", h))
        z += [(h * w).sum(1) / w.sum(1), (h - 1e9 * (1 - w)).max(1)]
    if arch in ("corr", "deepcorr"): z += [C]
    z = relu(L("z1", xp.concatenate(z, -1))); z = z + relu(L("z2", z)); Z = L("P", z).reshape(len(P), len(TAU), E); tm = xp.stack([g[:, list(t)].min(1) for t in TAU], -1)
    lo = xp.concatenate([(xp.einsum("se,bte->bst", W["e"][i], Z[:, j]) + W["c"][i] - 1e9 * (tm[:, None, j] == 0)).reshape(len(P), -1) for i, j in GR], -1); return lo, L("top", z)[:, 0], L("dep", z)

def load(f): W = dict(np.load(f)); return str(W.pop("arch")), W
def hits(lo, L, ks=(1, 5, 20, 50, 100, 200)):  # rank of every in-vocabulary true root; leaves (depth 0) and the others apart
    R = [(L[i, k, 0], (lo[i] > lo[i, IDX[L[i, k, 0], L[i, k, 1]]]).sum()) for i in range(len(L)) for k in range(4) if L[i, k, 0] >= 0]; r = np.array(R); leaf = np.array([SH[s][0] == "x" for s in r[:, 0]])
    return {n: [round(float((r[m, 1] < k).mean()), 3) for k in ks] for n, m in (("leaf", leaf), ("other", ~leaf))}

if __name__ == "__main__":
    import jax, jax.numpy as jnp, optax, time; arch, tr, te, steps, n, out = sys.argv[1:]; steps, n = int(steps), int(n); T, V = np.load(tr), np.load(te); rng = np.random.default_rng(0); t0 = time.time()
    P, g, L, top, dep = (T[k][:n] for k in ("P", "g", "L", "top", "depth")); L = np.where(L[..., 0] >= 0, IDX[L[..., 0], L[..., 1]], -1); C = np.concatenate([bank(P[i:i + 5000].astype("f4")) for i in range(0, n, 5000)]) if "corr" in arch else np.zeros((n, 1), "f4")
    def loss(W, P, C, g, L, top, dep):
        lo, tl, dl = apply(arch, W, P, C, g, jnp); lp = jax.nn.log_softmax(lo); ok = L >= 0
        a = -(jnp.where(ok, jnp.take_along_axis(lp, jnp.maximum(L, 0), 1), 0).sum(1) / jnp.maximum(ok.sum(1), 1)).mean()
        return a + .5 * optax.sigmoid_binary_cross_entropy(tl, top).mean() + .3 * optax.softmax_cross_entropy_with_integer_labels(dl, dep).mean()
    W = init(arch, rng); op = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(optax.warmup_cosine_decay_schedule(0, 2e-3, 200, steps), weight_decay=1e-4)); s = op.init(W)
    @jax.jit
    def step(W, s, *b): l, G_ = jax.value_and_grad(loss)(W, *b); u, s = op.update(G_, s, W); return optax.apply_updates(W, u), s, l
    ls = []
    for i in range(steps):
        j = rng.integers(n, size=256); W, s, l = step(W, s, P[j].astype("f4"), C[j], g[j], L[j], top[j].astype("f4"), dep[j]); ls.append(l)
    W = {k: np.asarray(v) for k, v in W.items()}; np.savez(out, arch=arch, **W); Pv = V["P"][:2000].astype("f4"); lo, tl, dl = apply(arch, W, Pv, bank(Pv), V["g"][:2000])
    print(arch, n, "tasks", steps, "steps", round(time.time() - t0), "s | loss", round(float(np.mean(ls[-100:])), 3), "| top-1/5/20/50/100/200", hits(lo, V["L"][:2000]), "| top acc", round(float(((tl > 0) == V["top"][:2000]).mean()), 3), "depth acc", round(float((dl.argmax(1) == V["depth"][:2000]).mean()), 3), flush=True)
