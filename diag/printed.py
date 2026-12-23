"""The equation of a state with every digit of its constants (sym as in new_law_drive.py)."""
import sympy as sp
def sym(e, xs, th):
    if e[0] in ("x", "1"): return xs[e[1]] if e[0] == "x" else sp.Integer(1)
    if e[0] in ("sc", "sh"): c = sp.Rational(e[2]) if len(e) > 2 else sp.Float(float(next(th)), 17); a = sym(e[1], xs, th); return c * a if e[0] == "sc" else c + a
    a = [sym(c, xs, th) for c in e[1:]]
    return dict(sq=lambda a: a ** 2, cube=lambda a: a ** 3, sqrt=sp.sqrt, inv=lambda a: 1 / a, neg=lambda a: -a, exp=sp.exp, ln=sp.log, sin=sp.sin, cos=sp.cos, add=sp.Add, mul=sp.Mul, sub=lambda a, b: a - b, div=lambda a, b: a / b, eml=lambda a, b: sp.exp(a) - sp.log(b))[e[0]](*a)
def expr(st, p):
    xs = sp.symbols(f"x1:{p + 1}", positive=True); K = len(st.trees); it = iter(st.v[1 + K:]); F = lambda v: sp.Float(float(v), 17); e = F(st.v[0]) + sum(F(b) * sym(t, xs, it) for b, t in zip(st.v[1:], st.trees)); return str(sp.exp(e) if st.top else e)
