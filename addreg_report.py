"""Per-suite table of addreg.py rows. usage: python addreg_report.py [SUITE...]   Lost cases: v2's answer passed the check (the truth), its lp vs cand's lp under the same posterior."""
import sys, os, json, collections, numpy as np
st = lambda r: r["status"].strip().splitlines()[-1][-60:] if not r["status"].startswith("crash") else r["status"].split(":")[0] + ": " + r["status"].strip().splitlines()[-1][-60:]
for s in sys.argv[1:] or "odd autofe linreg poisson nguyen classic wide new_forms".split():
    if not os.path.exists(f"results/addreg_v2_{s}.jsonl"): continue
    V, C = ({(r["case"], r["seed"]): r for r in map(json.loads, open(f"results/addreg_{v}_{s}.jsonl"))} for v in ("v2", "cand")); K = sorted(V.keys() & C.keys())
    print(f"\n## {s}: {len(K)} paired cases")
    for T in (120, 300):
        ok = lambda r: r["exact"] and r["secs"] <= T
        g, l = [k for k in K if ok(C[k]) and not ok(V[k])], [k for k in K if ok(V[k]) and not ok(C[k])]
        print(f"exact@{T}: v2 {sum(ok(V[k]) for k in K)}, cand {sum(ok(C[k]) for k in K)} | gained {len(g)} {g} | lost {len(l)}")
        for k in l:
            v, c = V[k], C[k]
            why = "unfinished: " + st(c) if c["status"] != "ok" else f"slower ({v['secs']} -> {c['secs']} s)" if c["exact"] else \
                  f"noise differs {v['rule_noise']}/{c['rule_noise']}: logZ truth - cand {v['logZ'] - c['logZ']:.2f}" if v["rule_noise"] != c["rule_noise"] else f"truth - cand lp {v['lp'] - c['lp']:+.2f} ({'HIGHER' if v['lp'] > c['lp'] else 'lower'})"
            print("  lost", k, why, "|", c["expr"][:120], "| truth:", v["expr"][:120])
    for n, R in (("v2", V), ("cand", C)):
        u = collections.Counter(st(R[k]) for k in K if R[k]["status"] != "ok")
        print(f"{n}: unfinished {dict(u)} {[k for k in K if R[k]['status'] != 'ok']} | peak MB max {max(R[k]['peak_mb'] for k in K)}, median {int(np.median([R[k]['peak_mb'] for k in K]))}")
    q = [C[k]["secs"] / V[k]["secs"] for k in K if V[k]["status"] == C[k]["status"] == "ok"]
    print(f"time cand / v2 (both finished, n = {len(q)}): median {np.median(q):.3f}; host factors {sorted({V[k]['host_factor'] for k in K})}")
