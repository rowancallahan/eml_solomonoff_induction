"""val(equation, X): plain numpy value of a printed equation, for linear_right.py."""
import re, numpy as np
G = dict(sin=np.sin, cos=np.cos, tan=np.tan, exp=np.exp, log=np.log, sqrt=np.sqrt, abs=np.abs, Abs=np.abs, square=np.square, sign=np.sign, __builtins__={})
def val(e, X):
    e = re.sub(r"\bX(\d+)", r"x\1", e.replace("^", "**")); J = {int(q) for q in re.findall(r"\bx(\d+)", e)}
    with np.errstate(all="ignore"): return np.broadcast_to(np.asarray(eval(e, G | {f"x{j}": X[:, j - 1] for j in J}), float), (len(X),)).copy()
