"""Exchange between auditor and drivers in a sealed test: drivers get X and y only and return equations, or their whole fitted model as coefficients; errors are computed by the auditor.
export: family_block.py export FIRST N DIR TAG [FAMILY=module, FROZEN=hash for test seeds] -> DIR/TAG_00.npz, .. (20 data sets each: SEED_X, SEED_y), DIR/TAG_sha256.json
A prediction pick (arm ends in _own) comes back as an npz beside the rows: for each data set and arm the arrays SEED|ARM|c (intercept, float64), |coef (float64), |kind (uint8, place in KINDS), |i, |j (uint16, inputs from 0), |w (float32); zero coefficients may be left out.  Its row has own = {"file": name of that npz} instead of expr."""
import os, sys, json, hashlib, importlib, numpy as np
KINDS = ("x", "sq", "cube", "log", "inv", "sin", "cos", "mul", "div"); PER = 20
def predict(Z, X):  # Z: dict c, coef, kind, i, j, w
    out = np.full(len(X), float(Z["c"]))
    for q, k in enumerate(KINDS):
        J = np.flatnonzero(Z["kind"] == q)
        for A in np.array_split(J, max(1, len(J) // 500)) if len(J) else (): a, b, w = X[:, Z["i"][A]], X[:, Z["j"][A]], Z["w"][A].astype(float); out += dict(x=lambda: a, sq=lambda: a ** 2, cube=lambda: a ** 3, log=lambda: np.log(a), inv=lambda: 1 / a, sin=lambda: np.sin(w * a), cos=lambda: np.cos(w * a), mul=lambda: a * b, div=lambda: a / b)[k]() @ Z["coef"][A]
    return out
def own_errors(D, path, seed, arm):
    with np.load(path) as f: Z = {k: f[f"{seed}|{arm}|{k}"] for k in ("c", "coef", "kind", "i", "j", "w")}
    assert len({len(Z[k]) for k in ("coef", "kind", "i", "j", "w")}) == 1; o = {}
    with np.errstate(all="ignore"):
        for k, X, f in (("mse_in", "Xt", "ft"), ("mse_ex", "Xe", "fe")): e = float(np.mean((predict(Z, D[X]) - D[f]) ** 2) / D[f].var()); o[k] = e if np.isfinite(e) else 1.
    return o
def pred_errors(D, path, seed, arm):  # methods without equation or coefficients (TabPFN): predictions for Xt and Xe, SEED|ARM|in and |ex
    o = {}
    with np.load(path) as f:
        for k, g in (("in", "ft"), ("ex", "fe")): v = f[f"{seed}|{arm}|{k}"]; assert v.shape == D[g].shape and v.dtype == np.float64 and np.isfinite(v).all(), (seed, arm, k); o[f"mse_{k}"] = float(np.mean((v - D[g]) ** 2) / D[g].var())
    return o
def export(first, n, out, tag):
    F = importlib.import_module(os.environ.get("FAMILY", "family")); os.makedirs(out, exist_ok=True); h = {}
    for q in range(0, n, PER):
        B = {s: F.draw(s) for s in range(first + q, first + min(n, q + PER))}; p = f"{out}/{tag}_{q // PER:02d}.npz"; np.savez_compressed(p, **{f"{s}_{k}": D[k] for s, D in B.items() for k in ("X", "y")}); h[os.path.basename(p)] = dict(file=hashlib.sha256(open(p, "rb").read()).hexdigest(), data=hashlib.sha256(b"".join(D[k].tobytes() for D in B.values() for k in ("X", "y"))).hexdigest())
    json.dump(h, open(f"{out}/{tag}_sha256.json", "w"), indent=1); print(len(h), "files,", round(sum(os.path.getsize(f"{out}/{k}") for k in h) / 1e6, 1), "MB, largest", round(max(os.path.getsize(f"{out}/{k}") for k in h) / 1e6, 1))
if __name__ == "__main__": assert sys.argv[1] == "export"; export(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:6])
