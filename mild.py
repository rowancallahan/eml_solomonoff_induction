"""Stand-in family: sparse linear, and sparse linear + a few mild terms (nothing nested).  Seeds 1,020,000-1,020,099 (development).
python mild.py export BLOCK.npz N  -> X and y only, with sha256 per set (format of new_law_drive).  sim(seed) also gives the truth.
Even seeds: linear, x ~ N(0,1) (half with AR(.7) between neighbours), s = 3 / 10 / 30 terms (at most N/4, p/2), SNR (variances) 2 or 10.
Odd seeds: 2-8 linear terms + 1-3 of interaction, square, ratio, ln, sin(w x), x uniform on [.5, 4], SNR 10 or 50.  Every term has sd U(.5, 1.5), either sign."""
import sys, json, hashlib, numpy as np, model
LO, HI = 1_020_000, 1_020_100; KIND = ("mul", "sq", "div", "ln", "sin")
def sim(seed, nt=2000):
    assert LO <= seed < HI, seed
    i, lin = (seed - LO) // 2, seed % 2 == 0; r = np.random.default_rng(seed); N = (50, 100, 200)[i // 3 % 3]; p = (30, 100, 300)[i % 3] if lin else (10, 30, 100, 300)[i % 4]; kinds = []
    if lin:
        s, snr, ar = min((3, 10, 30)[i // 9 % 3], N // 4, p // 2), r.choice([2, 10]), r.choice([0, .7]); X = r.standard_normal((N + nt, p))
        for j in range(1, p): X[:, j] = ar * X[:, j - 1] + np.sqrt(1 - ar ** 2) * X[:, j]
    else: s, snr, ar = int(r.choice([2, 4, 8])), r.choice([10, 50]), 0; X = r.uniform(.5, 4, (N + nt, p)); kinds = [KIND[i % 5], *r.choice(KIND, i // 5 % 3)]
    act = r.choice(p, s, replace=False); T = [(("x", int(j)), ()) for j in act]
    for k in kinds:  # each input of a mild term is one of the linear ones with probability 1/2
        while True:
            a, b = (int(r.choice(act) if r.random() < .5 else r.integers(p)) for _ in "ab"); e = (k, ("x", a), ("x", b)) if k in ("mul", "div") else (k, ("sc", ("x", a))) if k == "sin" else (k, ("x", a)); e = model.canon(e)
            if (k not in ("mul", "div") or a != b) and e not in [t for t, _ in T]: break
        T.append((e, (float(r.uniform(1, 3)),) if k == "sin" else ()))
    F = np.array([model.ev(e, X, iter(th)) for e, th in T]).T; b = r.choice([-1, 1], len(T)) * r.uniform(.5, 1.5, len(T)) / F.std(0); f = 1 + F @ b; y = f + f.std() / np.sqrt(snr) * r.standard_normal(N + nt); assert np.isfinite(y).all()
    return dict(X=X[:N], y=y[:N], f=f[:N], Xt=X[N:], ft=f[N:], items=T, b=b, p=p, N=N, s=s, snr=int(snr), ar=float(ar), kinds=[str(k) for k in kinds], lin=lin)
def export(path, n):
    D = {s: sim(s) for s in range(LO, LO + int(n))}; np.savez(path, **{f"{s}_{k}": D[s][k] for s in D for k in "Xy"})
    json.dump({s: hashlib.sha256(d["X"].tobytes() + d["y"].tobytes()).hexdigest() for s, d in D.items()}, open(path.removesuffix(".npz") + "_sha256.json", "w"))
if __name__ == "__main__": export(*sys.argv[2:])
