"""family_lin.py and family_lib.py (frozen, grid-linear bcefe73, imported unchanged from LIN) with 1/x in the term library for inputs that are positive in training (the auditor's rule for real data).  usage, rows and _own file as there; a fit can read only the _X and _y of its own fold (real_block.watch; field keys)."""
import sys, os; sys.path.insert(0, os.environ["LIN"]); import family_lin as M, family_lib as L, real_block as B
assert (M.sha(M.__file__)[:16], M.sha(L.__file__)[:16]) == ("201dda44f3832aed", "5f4b90d3dd93c4db"); lib = L.library; L.library = lambda X, y, arm: lib(X, y, arm, inv=True); L.__file__ = M.__file__ = os.path.abspath(__file__)
if __name__ == "__main__":
    if sys.argv[1] == "one": B.watch(L, sys.argv[2], sys.argv[3]); L.one(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6]), sys.argv[7])
    else: assert sys.argv[1] == "run"; M.run(*sys.argv[2:])
