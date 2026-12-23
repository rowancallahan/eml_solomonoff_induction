"""Draws the repeated laws of sine_draw.py again: the same laws as sine_draw.py join, faster, with a checkpoint after every law.
Why the same: (1) a tree whose law came before is refused in any case, so it need not be compared with the known laws first; the random numbers do not depend on that.  (2) A redraw made with only SOME earlier laws known is right if its result is none of the other earlier laws: it refuses at most fewer trees before the one it takes; else it is drawn again.
usage: sine_redraw.py test DIR OLD_TRUTHS SEEDS.. (against the original draw) | run DIR OLD_TRUTHS -> DIR/redraw.pkl, then sine_draw.py join uses it"""
import os, sys, json, time, pickle, multiprocessing, numpy as np; sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import new_laws as NL
FIRST = 870_120; NL.DEBUG = range(FIRST, FIRST + 240); REASON, SEEN, NOW = NL.reason, set(), [None]
def refits(X, f):
    if NL.key(NL.sym(NL.text(NOW[0]))) in SEEN: return "came before"
    i = np.random.default_rng(0).integers(0, len(X), 150); X, f = X[i], f[i]; f = (f - f.mean()) / f.std(); return next((k for n, k in enumerate(NL.known(X.shape[1])[1]) if NL.refit((n, X, f))), None)
def reason(t, *a): NOW[0] = t; return REASON(t, *a)
def fast(a): s, seen = a; SEEN.clear(); SEEN.update(seen); NL.reason, NL.refits = reason, refits; return s, NL.draw(s, frozenset(seen))
def load(d, old): return [t for q in (0, 60, 120, 180) for t in json.load(open(f"{d}/p_{q}.json"))], {t["key"] for t in json.load(open(old))}
def before(K, old, s): return old | {K[r] for r in range(FIRST, s)}
def run(d, old):
    T, old = load(d, old); K = {t["seed"]: t["key"] for t in T}; f = d + "/redraw.pkl"; new = pickle.load(open(f, "rb")) if os.path.exists(f) else {}; K |= {s: D["meta"]["key"] for s, D in new.items()}
    while bad := [s for s in sorted(K) if K[s] in before(K, old, s)]:
        print(time.strftime("%H:%M"), len(bad), "to draw", flush=True)
        with multiprocessing.Pool(4) as P:
            for s, D in P.imap_unordered(fast, [(s, before(K, old, s)) for s in bad], chunksize=1): new[s] = D; K[s] = D["meta"]["key"]; pickle.dump(new, open(f + ".tmp", "wb")); os.replace(f + ".tmp", f)
    print("done", len(new), "drawn again", sorted(new), flush=True)
def test(d, old, *S):
    T, old = load(d, old); K = {t["seed"]: t["key"] for t in T}; J = [(int(s), before(K, old, int(s))) for s in S]; O = []
    for s, b in J: t = time.time(); O.append(NL.draw(s, frozenset(b))); print(s, "original", round(time.time() - t, 1), "s", flush=True)
    for (s, b), o in zip(J, O): t = time.time(); assert NL.digest(fast((s, b))[1]) == NL.digest(o), s; print(s, "same law, same data", round(time.time() - t, 1), "s", flush=True)
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(run=run, test=test)[c](*a)
