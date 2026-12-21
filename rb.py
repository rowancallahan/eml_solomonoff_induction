"""Rao-Blackwellised estimates from graph-v2 chains (optional module; graph_eml.py unchanged).
Kernel K = uniform mixture, over a fixed coordinate set R (root trees, plus "top"), of Gibbs flips "c in / out given the rest of the state".
Each flip leaves pi invariant, so for any set A of states  pi(A) = E_pi[K(S, A)],  and  pi(c in S) = E_pi[pi(S + c) / (pi(S + c) + pi(S - c))].
Averaging K(S_t, .) over chain states replaces each visit indicator by its conditional expectation: same mean, smaller variance.
Every term is an exact cached score (m.state); a state holding 2+ copies of c is a fixed point of flip c (still pi-invariant)."""
import numpy as np
from scipy.special import logsumexp
import graph_eml as G

def pair(m, st, c):  # (state without c, state with c), or None
    if c == "top": return (m.state(0, st.items()), m.state(1, st.items())) if 1 in m.tops else None
    it = st.items(); th = [x[1] for x in it if x[0] == c]
    if len(th) > 1: return None
    base = [x for x in it if x[0] != c]; return m.state(st.top, base), m.state(st.top, base + [(c, th[0] if th else None)])

def kernel(m, st, R):  # K(st, .) as {state: prob} and the conditional inclusion prob of each coordinate
    out, inc = {}, {}
    for c in R:
        p = pair(m, st, c); l = np.array([p[0].lp, p[1].lp]) if p else None
        if p is None or not np.isfinite(l).any(): out[st] = out.get(st, 0) + 1 / len(R); inc[c] = float(c == "top" and st.top or c in st.trees); continue
        w = np.exp(l - logsumexp(l)); inc[c] = w[1]
        for s, wi in zip(p, w): out[s] = out.get(s, 0) + wi / len(R)
    assert abs(sum(out.values()) - 1) < 1e-9
    return out, inc

def coords(tr, burn=0): return ["top"] + sorted({e for t in tr for s in t[burn:] for e in s.trees}, key=repr)

def rb(m, tr, R=None, burn=0):
    """-> RB state masses {state: mass}, RB inclusion {coordinate: prob}, visit masses {state: freq}. R defaults to every root seen after burn-in (+ top)."""
    R = R or coords(tr, burn); M, I, V, memo, n = {}, dict.fromkeys(R, 0.), {}, {}, 0
    for t in tr:
        for st in t[burn:]:
            if st not in memo: memo[st] = kernel(m, st, R)
            K, inc = memo[st]; n += 1; V[st] = V.get(st, 0) + 1
            for s, w in K.items(): M[s] = M.get(s, 0) + w
            for c, w in inc.items(): I[c] += w
    return {s: w / n for s, w in M.items()}, {c: w / n for c, w in I.items()}, {s: w / n for s, w in V.items()}

def predictive(M, X):  # mixture posterior mean at X over the RB masses (states with a fit)
    from bench_unified import pred
    S = [(w, pred(s, X)) for s, w in M.items() if w > 0 and s.v is not None and np.isfinite(s.lp)]; S = [(w, f) for w, f in S if np.isfinite(f).all()]  # states finite on X
    return sum(w * f for w, f in S) / sum(w for w, _ in S)
