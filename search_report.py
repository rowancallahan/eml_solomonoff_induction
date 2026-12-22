"""Recovery, time and MAP log posterior of two code versions per suite. usage: [DET=1] python search_report.py c5 base  (reads results/search_{A,B}_{suite}.jsonl)"""
import json, sys, os, numpy as np
A, B = sys.argv[1:3]
KEYS = dict(sanity=("kind", "p", "dense", "seed"), odd=("target", "seed"), poisson=("truth", "N", "seed"), wide=("target", "nz", "seed"), classic=("target", "lvl", "seed"), rand=("seed",), rand_classic=("seed",))
OK = dict(sanity="passed", poisson="eml_ok", rand="rule_strict", rand_classic="rule_strict"); SEC = dict(poisson="eml_secs"); LP = dict(rand="rule_lp", rand_classic="rule_lp"); KEY = dict(poisson="eml_key", rand="rule_key", rand_classic="rule_key")
print(f"| suite | n | {A} recovered | {B} recovered | {A} rule | {B} rule | {A} median s | {B} median s | {A} mean s | {B} mean s | gained | lost | lp up > .05 | lp down > .05 |\n|" + "---|" * 14)
for s, kk in KEYS.items():
    if not all(os.path.exists(f"results/search_{t}_{s}.jsonl") for t in (A, B)): continue
    R = [{tuple(r[k] for k in kk): r for r in map(json.loads, open(f"results/search_{t}_{s}.jsonl"))} for t in (A, B)]; ks = [k for k in R[0] if k in R[1]]; ok, sec, lp = OK.get(s, "recovered"), SEC.get(s, "secs"), LP.get(s, "lp")
    c = lambda i, f=ok: sum(bool(R[i][k].get(f)) for k in ks); t = lambda i, g: g([R[i][k][sec] for k in ks if R[i][k].get(sec) is not None])
    g = [k for k in ks if R[0][k].get(ok) and not R[1][k].get(ok)]; l = [k for k in ks if R[1][k].get(ok) and not R[0][k].get(ok)]
    d = [R[0][k][lp] - R[1][k][lp] for k in ks if R[0][k].get(lp) is not None and R[1][k].get(lp) is not None]
    print(f"| {s} | {len(ks)} | {c(0)} | {c(1)} | {c(0, 'rule_recovered') if s in ('wide', 'classic', 'odd') else '-'} | {c(1, 'rule_recovered') if s in ('wide', 'classic', 'odd') else '-'} | {t(0, np.median):.1f} | {t(1, np.median):.1f} | {t(0, np.mean):.1f} | {t(1, np.mean):.1f} | {len(g)} | {len(l)} | {sum(x > .05 for x in d)} | {sum(x < -.05 for x in d)} |")
    if os.environ.get("DET"):
        for tag, L in (("gained", g), ("lost", l)):
            for k in L: print("   ", tag, k, "|", (R[0][k].get(KEY.get(s, "key")) or R[0][k].get("status") or "")[:60], "|", (R[1][k].get(KEY.get(s, "key")) or R[1][k].get("status") or "")[:60], "| lp", R[0][k].get(lp), R[1][k].get(lp))
