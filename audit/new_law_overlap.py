"""Footnote: how many of the 360 new laws have the form of a law used in development after the list of 416 was made (seeds 700,000-799,999; stored truth strings).  By form: constants, an outer a + b *, the order of the inputs ignored (new_laws.key); compared alone and with b x1.
usage, in the grid-linear checkout: new_law_overlap.py DEVLAWS.json"""
import os, sys, re, json; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.getcwd()]
import sympy as sp, new_laws as NL, truths as T, bench_classic as BC, leads as L
def read(t):
    t = re.sub(r"exp\(-\)\((x\d+)\)", r"exp(-\1)", t)  # core_poly writes exp(-x5) as exp(-)(x5)
    m = re.search(r"jitter\[(.*?)\](?=\)|$| \+ | - )", t)
    e = NL.sym((t if not m else t.replace(m[0], "(" + str(T.sym("classic", m[1], 0, len(BC.T[m[1]][2]))) + ")")).replace("^", "**")); return e
D = json.load(open(sys.argv[1])); K, bad, big = {}, [], 0
for t in D:
    try: e = read(t)
    except (sp.SympifyError, SyntaxError, KeyError, TypeError) as q: bad.append((type(q).__name__, t[:90])); continue
    v = sorted(e.free_symbols, key=str)
    if len(v) > 4: big += 1; continue
    K.setdefault(NL.key(e), t)
print(len(D), "development laws:", big, "with more than 4 inputs (new laws have at most 4),", len(bad), "not readable,", len(K), "different forms", {b[0]: b[1] for b in bad}); old = {NL.key(NL.sym(s)) for s in json.load(open(NL.H + "/new_laws_known.json"))}; print("forms not in the list of 416:", len(set(K) - old))
N = json.load(open(L.H + "/data_new_laws/block_truths.json")); hit = [(m["seed"], w, K[k]) for m in N for w, k in (("law", m["key"]), ("law + b x1", NL.key(NL.sym(m["truth"])))) if k in K]; print("new laws with a development form:", len({h[0] for h in hit})); [print(" ", h, next(m["truth"] for m in N if m["seed"] == h[0])) for h in hit]
