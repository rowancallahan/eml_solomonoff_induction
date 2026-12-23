"""Posterior of an improvement, in place of p values (owner, 23 December).  Unit = data set, paired; d > 0 means ours is better.
error(d): Bayesian bootstrap (flat Dirichlet weights on the data sets) -> draws of the mean improvement in squared error.
rate(a, b): right answers of ours and of the other -> draws of the difference in the share right; Dirichlet(1/2, 1/2, 1/2) on (only ours, only the other, no difference).
tau: sceptical prior N(0, tau^2) on the improvement, for our own variants, most of which do little; None = flat, for the final comparison with rivals.
verdict, by the credible interval against a minimum amount (AMOUNT: error .01, right answers 3 points): "ahead by the amount" if the whole interval is above it; "ahead, amount open" if it is above 0 only; "BEHIND" if it is below 0; "equal" if it lies within +-amount; else "open".
AMOUNT for the squared error of our own variants (owner, 23 December): .01 or 10% of our gap to the leader, whichever is bigger: gap_amount(base, leaders), both from the BASE version on the same data sets, fixed before the variant is run.  Against a rival itself: .01.
No normal errors are assumed: the intervals come from reweighting the observed differences.  Only the sceptical prior on the MEAN improvement (tau) is normal.
Interval: 95% for sealed tests (final), 80% for choosing among our own variants (development)."""
import numpy as np
AMOUNT, TAU, DRAWS = dict(error=.01, rate=.03), dict(error=.02, rate=.05), 100_000
def shrink(z, tau, rng): w = np.exp(-.5 * (z / tau) ** 2); return z if tau is None else rng.choice(z, len(z), p=w / w.sum())
def error(d, tau=None, seed=0):
    d = np.asarray(d, float); assert np.isfinite(d).all() and len(d) >= 5; rng = np.random.default_rng(seed); z = np.concatenate([(lambda g: g @ d / g.sum(1))(rng.standard_exponential((DRAWS // 20, len(d)))) for _ in range(20)]); return z if tau is None else shrink(z, tau, rng)
def rate(a, b, tau=None, seed=0):
    a, b = np.asarray(a, bool), np.asarray(b, bool); assert a.shape == b.shape; u, v = int((a & ~b).sum()), int((b & ~a).sum()); rng = np.random.default_rng(seed); g = rng.dirichlet([u + .5, v + .5, len(a) - u - v + .5], DRAWS); z = g[:, 0] - g[:, 1]; return z if tau is None else shrink(z, tau, rng)
def gap_amount(base, leaders):  # mean errors: ours before the change; {arm: mean error} of the others on the same sets
    assert leaders and min(base, *leaders.values()) >= 0; return max(AMOUNT["error"], .1 * (base - min(leaders.values())))
def summary(z, kind, level=.95, amount=None):
    m = AMOUNT[kind] if amount is None else amount; lo, hi = np.percentile(z, [50 - 50 * level, 50 + 50 * level]); return dict(median=float(np.median(z)), lo=float(lo), hi=float(hi), better=float((z > 0).mean()), by_amount=float((z > m).mean()), verdict="ahead by the amount" if lo > m else "ahead, amount open" if lo > 0 else "BEHIND" if hi < 0 else "equal" if -m < lo and hi < m else "open")
def show(z, kind, level=.95, amount=None): f = (lambda v: f"{100 * v:+.1f}") if kind == "rate" else (lambda v: f"{v:+.3f}"); a, b = summary(z, kind, .95, amount), summary(z, kind, .8, amount); s = a if level == .95 else b; return f"{f(a['median'])} | {f(a['lo'])} to {f(a['hi'])} | {f(b['lo'])} to {f(b['hi'])} | {a['by_amount']:.2f} | {s['verdict']}"
HEAD = "improvement | 95% interval | 80% interval | P(more than the amount) | verdict"
if __name__ == "__main__":  # test on known cases: the 95% interval holds the true value in about 95% of repeated draws, also for skewed differences
    rng = np.random.default_rng(1); hit = [0, 0, 0]; T = 400; DRAWS = 4000
    for t in range(T):
        d = .05 + rng.standard_normal(100) * .2; s = summary(error(d, seed=t), "error"); hit[0] += s["lo"] <= .05 <= s["hi"]
        d = np.where(rng.random(100) < .15, rng.exponential(.3, 100), 0.); s = summary(error(d, seed=t), "error"); hit[1] += s["lo"] <= .045 <= s["hi"]
        q = rng.choice(3, 100, p=[.15, .05, .8]); s = summary(rate(q == 0, q == 1, seed=t), "rate"); hit[2] += s["lo"] <= .10 <= s["hi"]
    print("share of intervals holding the truth: normal, skewed, rate:", [round(h / T, 3) for h in hit]); assert all(h / T > .9 for h in hit)
    assert np.allclose([gap_amount(2., dict(leader=1.)), gap_amount(.1, dict(leader=0.)), gap_amount(.2, dict(other=.3))], [.1, .01, .01])  # the owner's two examples; .01 where we lead
    z = np.zeros(100); assert summary(error(z), "error")["verdict"] == "equal" and summary(error(z - .1), "error")["verdict"] == "BEHIND" and summary(error(z + .1), "error")["verdict"] == "ahead by the amount" and summary(error(z + .005), "error")["verdict"] == "ahead, amount open"; print("ok")
