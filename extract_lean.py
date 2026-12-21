"""Certified extraction: recovered EML graph (JSON) -> Lean file with a proved closed form.

Usage: python extract_lean.py [dir ...]   (default: results/graph_models, results/graph_models_examples)

JSON schema (one model per file):
  name    : str (identifier)
  p       : number of inputs x0..x{p-1}
  link    : "identity" | "log"
  domain  : {"x0": "pos", ...}           inputs not listed are any real
  a       : const expr                    output intercept (real)
  nodes   : [{"id": str, "left": SLOT, "right": SLOT}]   topological order
  roots   : [{"b": const expr, "node": id}]
  equation: sympy expr in x0.. (optional; derived with sympy for real-weight graphs)
  SLOT    = {"c": const expr, "w": {"x3": const expr, "n0": const expr}}
Const exprs are sympy strings: rationals, E, pi, I, log/exp/sqrt of those.
Floats ("6.674e-11") are read as their exact decimal rational (6674/10^14) and flagged:
the Lean theorem is about that decimal, which differs from the IEEE double by < 1 ulp.
"""
import json, re, subprocess, sys
from pathlib import Path
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, rationalize

ROOT = Path(__file__).parent
LEAN = ROOT / "lean"
OUT = LEAN / "EmlProofs" / "Extracted"
FAIL = LEAN / "extract_failed"
TR = standard_transformations + (rationalize,)
FLOAT = re.compile(r"\d*\.\d+(e[-+]?\d+)?|\d+e[-+]?\d+", re.I)


def const(s, floats):
    s = str(s)
    if FLOAT.search(s):
        floats.append(s)
    return parse_expr(s, transformations=TR, local_dict={"E": sp.E, "I": sp.I, "pi": sp.pi})


def lean_real(e):
    """sympy real expression -> Lean ℝ term (variables x_j -> `x j`)."""
    e = sp.sympify(e)
    if e.is_Integer or e.is_Rational:
        return f"({e.p} : ℝ)" if e.q == 1 else f"(({e.p} : ℝ) / {e.q})"
    if e == sp.E:
        return "Real.exp 1"
    if e == sp.pi:
        return "Real.pi"
    if e.is_Symbol:
        return f"x {int(str(e)[1:])}"
    if e.is_Add:
        return "(" + " + ".join(lean_real(t) for t in e.args) + ")"
    if e.is_Mul:
        return "(" + " * ".join(lean_real(t) for t in e.args) + ")"
    if e.is_Pow:
        b, n = e.args
        if n == sp.Rational(1, 2):
            return f"Real.sqrt ({lean_real(b)})"
        if n.is_Integer and n > 0:
            return f"({lean_real(b)} ^ ({n} : ℕ))"
        if n.is_Integer and n < 0:
            return f"({lean_real(b)} ^ ({-n} : ℕ))⁻¹"
        return f"({lean_real(b)} ^ {lean_real(n)})"
    fn = {sp.exp: "Real.exp", sp.log: "Real.log", sp.sin: "Real.sin", sp.cos: "Real.cos"}
    if e.func in fn:
        return f"{fn[e.func]} ({lean_real(e.args[0])})"
    raise ValueError(f"no Lean printer for {e}")


def lean_cplx(e):
    e = sp.nsimplify(sp.expand(e)) if not e.free_symbols else e
    re_, im_ = sp.re(e), sp.im(e)
    r = f"(({lean_real(re_)} : ℝ) : ℂ)"
    return r if im_ == 0 else f"({r} + (({lean_real(im_)} : ℝ) : ℂ) * Complex.I)"


def build(m):
    floats, p = [], m["p"]
    nodes = {}
    pos = {k for k, v in m.get("domain", {}).items() if v == "pos"}
    xs = [sp.Symbol(f"x{j}", positive=True) if f"x{j}" in pos else sp.Symbol(f"x{j}", real=True) for j in range(p)]
    real = True

    def slot(sd):
        nonlocal real
        c = const(sd.get("c", 0), floats)
        real &= sp.im(c) == 0
        xw = {int(k[1:]): const(v, floats) for k, v in sd.get("w", {}).items() if k.startswith("x")}
        nw = [(k, const(v, floats)) for k, v in sd.get("w", {}).items() if not k.startswith("x")]
        for v in list(xw.values()) + [v for _, v in nw]:
            real &= sp.im(v) == 0
        S = sorted(xw)
        if S:
            body = " else ".join(f"if j = {j} then {lean_cplx(xw[j])}" for j in S) + " else 0"
            term = f"Slot.lin {lean_cplx(c)} {{{', '.join(map(str, S))}}} (fun j => {body})"
        else:
            term = f"Slot.const {lean_cplx(c)}"
        val = c + sum(xw[j] * xs[j] for j in S)
        for k, v in nw:
            nl, nr, nv = nodes[k]
            term = f"Slot.plus ({term}) {lean_cplx(v)} ({nl}) ({nr})"
            val = val + v * nv
        return term, val

    conds = []  # log arguments not provably positive from the domain: the graph is only defined where they are > 0 (written to the JSON as "assume")
    for nd in m["nodes"]:
        lt, lv = slot(nd["left"])
        rt, rv = slot(nd["right"])
        c_ = sp.expand_log(sp.expand(rv)) if real else sp.simplify(sp.expand_complex(rv))  # complex-weight slot: keep the condition when its value is a real expression (e.g. sin x)
        if (real or not c_.has(sp.I)) and c_.is_positive is not True and c_ not in conds: conds.append(c_)
        nodes[nd["id"]] = (lt, rt, sp.exp(lv) - sp.log(rv))
    roots, f = [], const(m["a"], floats)
    for r in m["roots"]:
        b = const(r["b"], floats)
        real &= sp.im(b) == 0
        lt, rt, v = nodes[r["node"]]
        roots.append(f"({lean_cplx(b)}, {lt}, {rt})")
        f = f + b * v
    if "equation" in m:
        eq = const(m["equation"], floats).subs({sp.Symbol(f"x{j}"): xs[j] for j in range(p)})
    else:
        assert real, "complex weights: give `equation`"
        g = sp.exp(f) if m["link"] == "log" else f
        eq = sp.simplify(sp.powsimp(sp.expand_log(g, force=True), force=True))
    if "assume" in m: conds = [const(a, floats).subs({sp.Symbol(f"x{j}"): xs[j] for j in range(p)}) for a in m["assume"]]
    eq = sp.expand_log(eq)  # log(a/b) -> log a - log b under the positive-domain assumptions
    return dict(roots=roots, a=lean_real(const(m["a"], [])), eq=eq, conds=conds, real=real, floats=floats, pos=pos)


def lean_file(m, b):
    n, p = m["name"], m["p"]
    mod = "".join(w.capitalize() for w in n.split("_"))
    hyps = " ".join([f"(h{k[1:]} : 0 < x {k[1:]})" for k in sorted(b["pos"])] + [f"(c{i} : 0 < {lean_real(c)})" for i, c in enumerate(b["conds"])])
    ev = "evalLog" if m["link"] == "log" else "evalId"
    if b["real"]:
        proof = (f"  rw [Model.{ev}, Model.pred_eq _ _ (by eml_ok [G])]\n"
                 f"  simp [Model.predR, G, Slot.evalR, Slot.const, Slot.var, -Complex.ofReal_exp]\n  all_goals eml_close")
    else:
        proof = (f"  simp [Model.{ev}, Model.pred, G, Slot.eval, Slot.const, Slot.var, eml_x_one, Complex.exp_re,\n"
                 f"    Complex.exp_im, Complex.mul_re, Complex.mul_im, -Complex.ofReal_exp]\n  all_goals ring_nf\n  all_goals (try simp (disch := eml_pos) [eml_one_re, eml_one_im, sin_slot1, sin_slot2, eml_one_ofReal, eml_one_cexp, eml_one_cexp_neg, sin_cast, cexp_one_cast, -Complex.ofReal_exp, -Complex.ofReal_sin])\n  all_goals (try eml_close)\n  all_goals (try simp)\n  all_goals (try simp (disch := eml_pos) [eml_one_re, eml_one_im, sin_slot1, sin_slot2, eml_one_ofReal, eml_one_cexp, eml_one_cexp_neg, sin_cast, cexp_one_cast, -Complex.ofReal_exp, -Complex.ofReal_sin])\n  all_goals (try eml_close)\n  all_goals (try simp)")
    roots = ",\n    ".join(b["roots"])
    fl = f"\nFloats read as exact decimals: {', '.join(b['floats'])}." if b["floats"] else ""
    A_, B_ = sp.Wild("a"), sp.Wild("b")  # condition 1 - a^2/b^2 > 0 (a, b = x_j, x_k): the Ok goal of its log node reads 2 ln a - 2 ln b < 0; the lemma gives ln a < ln b
    mono = "".join(f"\nset_option hygiene false in\nmacro_rules | `(tactic| eml_pos_hyp) => `(tactic| linarith [log_lt_of_sq_div (x {str(m[A_])[1:]}) (x {str(m[B_])[1:]}) h{str(m[A_])[1:]} h{str(m[B_])[1:]} c{i}])\n"
                   for i, c in enumerate(b["conds"]) if (m := c.match(1 - A_ ** 2 / B_ ** 2)) and str(m[A_]).startswith("x") and str(m[B_]).startswith("x"))
    rules = "".join(f"\nset_option hygiene false in\nmacro_rules | `(tactic| eml_pos_hyp) => `(tactic| (refine lt_of_lt_of_eq c{i} ?_; ring1))\n" for i in range(len(b["conds"]))) + mono
    src = f"""import EmlProofs.Extract

/-! Certified extraction of `{n}` (generated by `extract_lean.py`; do not edit).{fl} -/

open Eml Graph Complex

set_option linter.unusedSimpArgs false
{rules}
namespace Eml.Extracted.{mod}

noncomputable def G : Model (Fin {p}) := ⟨{b['a']},
  [{roots}]⟩

theorem cert (x : Fin {p} → ℝ) {hyps} :
    G.{ev} x = {lean_real(b['eq'])} := by
{proof}

end Eml.Extracted.{mod}
"""
    return mod, src


def main(dirs):
    OUT.mkdir(parents=True, exist_ok=True)
    FAIL.mkdir(exist_ok=True)
    for old in FAIL.glob("*"):
        old.unlink()
    ok, report = [], []
    files = [f for d in dirs if Path(d).is_dir() for f in sorted(Path(d).glob("*.json"))]
    for f in files:
        m = json.loads(f.read_text())
        try:
            b = build(m)
            mod, src = lean_file(m, b)
        except Exception as e:
            report.append(dict(name=m.get("name", f.stem), ok=False, reason=f"generator: {e}"))
            continue
        path = OUT / f"{mod}.lean"
        path.write_text(src)
        r = subprocess.run(["lake", "env", "lean", str(path)], cwd=LEAN, capture_output=True, text=True)
        good = r.returncode == 0 and "sorry" not in r.stdout
        errs = [l for l in r.stdout.splitlines() if "error" in l][:3]
        if good:
            ok.append(mod)
        else:
            path.rename(FAIL / f"{mod}.lean")
            (FAIL / f"{mod}.log").write_text(r.stdout + r.stderr)
        report.append(dict(name=m["name"], ok=good, equation=str(b["eq"]), floats=b["floats"],
                           complex=not b["real"], reason="; ".join(errs)))
        print(("CERTIFIED " if good else "FAILED    ") + m["name"], "|", b["eq"], "|", "; ".join(errs)[:200])
    for old in OUT.glob("*.lean"):
        if old.stem not in ok:
            old.unlink()
    agg = "\n".join(f"import EmlProofs.Extracted.{x}" for x in sorted(ok))
    (LEAN / "EmlProofs" / "Extracted.lean").write_text(agg + "\n")
    (ROOT / "results" / "extract_lean.json").write_text(json.dumps(report, indent=1))
    print(f"{len(ok)}/{len(report)} certified")


if __name__ == "__main__":
    main(sys.argv[1:] or [ROOT / "results" / "graph_models", ROOT / "results" / "graph_models_examples"])
