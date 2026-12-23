"""Folds and error for the new real sets (notes/real_test_plan.md).  folds(name, n) -> fold number of each row, after the cleaning and the 1,500-row cap; the same for every method.  TEST sets need FROZEN=hash.
error(name, y, fits) -> relative squared error; fits[i] = predictions for the rows of fold i in row order, or None if the fit failed or was late (then the training mean counts)."""
import os, json, zlib, numpy as np
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/real_split.json"))); DEV, TEST = ({k for v in S[h].values() for k in v} for h in ("development", "TEST")); K = 5
def folds(name, n): assert name in DEV or name in TEST and os.environ.get("FROZEN"), "sealed until a version is frozen"; assert 40 <= n <= 1500; return np.random.default_rng([zlib.crc32(name.encode()), K]).permutation(n) % K
def error(name, y, fits):
    f = folds(name, len(y)); assert len(fits) == K; a = b = 0.
    for i in range(K):
        t, m = y[f == i], y[f != i].mean(); v = fits[i]; ok = v is not None and np.isrealobj(v) and np.isfinite(v).all(); assert v is None or np.shape(v) == t.shape; a += ((np.asarray(v, float) - t) ** 2).sum() if ok else ((m - t) ** 2).sum(); b += ((m - t) ** 2).sum()
    return dict(rel=float(a / b), capped=float(min(1, a / b)), failed=sum(v is None or not np.isfinite(v).all() for v in fits))
if __name__ == "__main__":
    y = np.random.default_rng(0).normal(size=71); f = folds("riboflavin", 71); assert sorted(np.bincount(f)) == [14, 14, 14, 14, 15]; assert error("riboflavin", y, [None] * K)["rel"] == 1 and error("riboflavin", y, [y[f == i] for i in range(K)])["rel"] == 0 and error("riboflavin", y, [np.full((f == i).sum(), np.nan) for i in range(K)])["failed"] == K
    sealed = False
    try: folds("NIR", 166)
    except AssertionError: sealed = True
    assert sealed and not DEV & TEST; print("ok")
