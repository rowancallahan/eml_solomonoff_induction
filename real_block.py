"""Export of the real sets for the frozen drivers (rules: notes/real_test_plan.md on grid-audit).  One file per set, TAG_qq.npz, five folds in it; data set number SET*10+FOLD, arrays _X, _y = training rows, _Z = inputs of the held-out rows, _c = numbers of the kept columns (those not constant in the training rows; x1, x2, .. count these).
No fold comes with its own held-out y.  All five together hold every y (each row is in training four times), so a host could look it up in another fold; no driver does.
usage: python real_block.py RD DIR TAG NAME ..   for TEST by the auditor, FROZEN=hash set; RD = checkout of branch real-data (real_sets.py, audit/real_folds.py) with its raw files
TAG_sha256.json: hash, rows, columns p of the cleaned set, side = p <= 50.  TAG_map.json: qq -> name, for the auditor only."""
import os, sys, json, hashlib, numpy as np
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def check(p): h = sha(p); assert json.load(open(p.rsplit("_", 1)[0] + "_sha256.json"))[os.path.basename(p)]["file"] == h, "not the exported file"; return h
def watch(mod, block, s, allowed="Xyc"):  # in the process of one fit: only the arrays allowed of data set s can be read from the block, and every ROW line that mod prints gets keys = those that were read
    block, ok, seen, get = os.path.abspath(block), {f"{s}_{a}" for a in allowed}, set(), np.lib.npyio.NpzFile.__getitem__
    def item(self, k):
        if os.path.abspath(self.zip.filename) == block: assert k in ok, (k, "belongs to another fold or is held out"); seen.add(k)
        return get(self, k)
    np.lib.npyio.NpzFile.__getitem__ = item; mod.print = lambda t, **k: print("ROW " + json.dumps(json.loads(t[4:]) | dict(keys=sorted(seen))) if str(t).startswith("ROW ") else t, **k)
def folds(X, y, f):  # fold -> training X, y, held-out X, kept columns, held-out y
    for k in range(5): t = f != k; c = np.flatnonzero(np.ptp(X[t], 0) > 0); assert len(c) and t.sum() >= 30 and (~t).sum() >= 3; yield k, np.ascontiguousarray(X[t][:, c]), y[t], np.ascontiguousarray(X[~t][:, c]), c, y[~t]
def export(rd, d, tag, *names):
    rd, d = os.path.abspath(rd), os.path.abspath(d); os.makedirs(d); os.chdir(rd); sys.path[:0] = [rd, rd + "/audit"]; import real_sets as S, real_folds as F; H = {}; names = sorted(names); assert len(set(names)) == len(names) < 100 and tag.isalnum()
    for q, n in enumerate(names):
        X, y, _ = S.load(n); f = F.folds(n, len(y)); assert np.isfinite(X).all() and np.isfinite(y).all() and set(f) == set(range(5)); p = f"{d}/{tag}_{q:02d}.npz"
        np.savez_compressed(p, **{f"{q * 10 + k}_{a}": v for k, *V, _ in folds(X, y, f) for a, v in zip("XyZc", V)}); assert os.path.getsize(p) < float(os.environ.get("MAXMB", 95)) * 1e6, (n, "too large for one file in git"); H[os.path.basename(p)] = dict(file=sha(p), n=len(y), p=X.shape[1], side=X.shape[1] <= 50)
    json.dump(H, open(f"{d}/{tag}_sha256.json", "w"), indent=1); json.dump({f"{q:02d}": n for q, n in enumerate(names)}, open(f"{d}/{tag}_map.json", "w"), indent=1); print(len(H), "sets, MB:", {n: round(os.path.getsize(f"{d}/{n}") / 1e6, 1) for n in H})
if __name__ == "__main__": export(*sys.argv[1:])
