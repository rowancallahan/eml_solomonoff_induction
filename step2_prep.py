"""Arms of step 2 (notes/theory.md): copies of this package with one change each.   python step2_prep.py DIR"""
import os, sys, shutil, glob; D = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
E = dict(copies=[("lgamma(K + 1) - sum(lgamma(trees.count(e) + 1) for e in set(trees))", "lgamma(K + 1)", 1)], start=[("< 1e12", "< np.inf", 2)],
         pointer=[("        if not nth(e): seen.add(e)\n        return L[e[0]]", "        c = L[e[0]]", 1), ("+ sum(b(c) for c in kids(e))\n    return sum", "+ sum(b(c) for c in kids(e))\n        if not nth(e): seen.add(e)\n        return c\n    return sum", 1)])
for arm, C in dict(base=[], start=E["start"], all=E["copies"] + E["start"] + E["pointer"]).items():
    os.makedirs(f"{D}/{arm}"); [shutil.copy(f, f"{D}/{arm}") for f in glob.glob(H + "/*.py")]; s = open(H + "/model.py").read()
    for a, b, n in C: assert s.count(a) == n, (arm, a, s.count(a)); s = s.replace(a, b)
    open(f"{D}/{arm}/model.py", "w").write(s)
